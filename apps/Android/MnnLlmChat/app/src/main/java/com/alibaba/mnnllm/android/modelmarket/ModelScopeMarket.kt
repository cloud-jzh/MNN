package com.alibaba.mnnllm.android.modelmarket

import android.content.Context
import android.util.Log
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.util.Collections

/**
 * Discovers runnable MNN-format models on ModelScope at runtime, so newly released
 * models appear in the market without waiting for a market-config update.
 *
 * Port of the iOS ModelScopeMarket (alibaba/MNN PR #5132), extended with a
 * remotely-configurable source list:
 *  - paginate the openapi catalog for owner=MNN
 *  - plus any owners / explicit repos listed in extra_market_sources.json
 *    (fetched from a remote JSON so new sources need no app update)
 *  - keep eligible repositories (not gated, <= 16GB, no -npu/-opencl suffix,
 *    and not TTS/embedding/reranker packages, which are not chat models)
 *  - validate package layout via the repo file list, cached per revision
 *  - persist a snapshot of the last good result and fall back to it when offline
 */
object ModelScopeMarket {

    private const val TAG = "ModelScopeMarket"
    private const val CATALOG_URL = "https://modelscope.cn/openapi/v1/models"
    private const val FILES_URL = "https://modelscope.cn/api/v1/models/%s/repo/files?Root=&Revision=master"
    private const val PAGE_SIZE = 50
    private const val MAX_PAGES = 20
    private const val EXTRA_OWNER_MAX_PAGES = 4
    private const val MAX_FILE_SIZE_BYTES = 16L * 1024 * 1024 * 1024
    private const val CHECK_CONCURRENCY = 4
    private const val FORMATS_CACHE_FILE = "ms_formats_v1.json"
    private const val SNAPSHOT_CACHE_FILE = "ms_catalog_v1.json"
    private const val EXTRA_SOURCES_ASSET = "extra_market_sources.json"
    private const val EXTRA_SOURCES_CACHE_FILE = "ms_extra_sources_v1.json"

    // Editable without an app update: add owners or single repos on GitHub and the
    // market picks them up on the next refresh.
    private val EXTRA_SOURCES_REMOTE_URLS = listOf(
        "https://cdn.jsdelivr.net/gh/cloud-jzh/MNN@build-apk/apps/Android/MnnLlmChat/app/src/main/assets/extra_market_sources.json",
        "https://raw.githubusercontent.com/cloud-jzh/MNN/build-apk/apps/Android/MnnLlmChat/app/src/main/assets/extra_market_sources.json"
    )

    /** Packages that pass the llm layout check but are not chat models. */
    private val DEFAULT_EXCLUDED_KEYWORDS = listOf("tts", "embedding", "rerank")
    private val EXCLUDED_SUFFIXES = listOf("-npu", "-opencl")

    private val discoverMutex = Mutex()

    data class MsRepository(
        val id: String,
        @SerializedName("last_modified") val lastModified: String = "",
        @SerializedName("file_size") val fileSize: Long = 0L,
        val gated: Boolean = false
    ) {
        val name: String
            get() = id.substringAfter('/', "")

        /** Mirrors the iOS eligibility filter, deliberately generous. */
        fun isEligible(excludedKeywords: List<String>): Boolean {
            if (name.isEmpty() || name == "." || name == "..") return false
            if (gated) return false
            if (fileSize <= 0L || fileSize > MAX_FILE_SIZE_BYTES) return false
            val lower = name.lowercase()
            if (excludedKeywords.any { lower.contains(it) }) return false
            return EXCLUDED_SUFFIXES.none { lower.endsWith(it) }
        }

        /** Rough parameter-count estimate from package size (INT4 is about 0.5 bytes per param). */
        val estimatedParamsB: Double
            get() = kotlin.math.round(fileSize * 2.0 / 1e9 * 10.0) / 10.0
    }

    /** Remote-editable discovery sources (extra_market_sources.json). */
    private class ExtraSources(
        val owners: List<String> = emptyList(),
        val repos: List<String> = emptyList(),
        val excludedKeywords: List<String> = DEFAULT_EXCLUDED_KEYWORDS
    )

    private class FormatCheck(
        val revision: String = "",
        val supported: Boolean = false
    )

    /** Gson target: HashMap<String, FormatCheck>. */
    private class FormatCheckMap : HashMap<String, FormatCheck>()

    /** Gson target: List<MsRepository>. */
    private class MsRepositoryList : ArrayList<MsRepository>()

    private class CatalogContents(
        val models: List<MsRepository> = emptyList(),
        val total_count: Int = 0,
        val page_number: Int = 0
    )

    private class CatalogPage(
        val data: CatalogContents? = null
    )

    private class FileEntry(val Name: String = "", val Size: Long = 0)

    private class FileListData(val Files: List<FileEntry> = emptyList())

    private class FileListResponse(val Data: FileListData? = null)

    /**
     * Returns the currently runnable MNN-format repositories, newest first.
     * Never throws: on failure it returns the persisted snapshot, else an empty list.
     */
    suspend fun discover(context: Context, client: OkHttpClient, gson: Gson): List<MsRepository> =
        withContext(Dispatchers.IO) {
            // Serialize concurrent callers (background refresh and market load) so we
            // don't issue two overlapping catalog downloads.
            discoverMutex.withLock {
                try {
                    val extraSources = loadExtraSources(context, client, gson)
                    val cacheDir = File(context.filesDir, "modelscope_market").apply { mkdirs() }
                    val formatsFile = File(cacheDir, FORMATS_CACHE_FILE)
                    val snapshotFile = File(cacheDir, SNAPSHOT_CACHE_FILE)

                    // 1. Catalogs: owner=MNN plus the configured extra owners.
                    val repositories = LinkedHashMap<String, MsRepository>()
                    var totalCount = 0
                    var mnnCatalogSeen = false
                    for (owner in listOf("MNN") + extraSources.owners) {
                        var pageNumber = 1
                        val ownerMaxPages = if (owner == "MNN") MAX_PAGES else EXTRA_OWNER_MAX_PAGES
                        while (pageNumber <= ownerMaxPages) {
                            val url = "$CATALOG_URL?owner=$owner&page_size=$PAGE_SIZE&page_number=$pageNumber"
                            val page = getJson(client, gson, url, CatalogPage::class.java) ?: break
                            val contents = page.data ?: break
                            if (contents.page_number != pageNumber) break
                            if (owner == "MNN") {
                                totalCount = contents.total_count
                                mnnCatalogSeen = true
                            }
                            contents.models?.forEach { repo ->
                                if (repo.isEligible(extraSources.excludedKeywords)) repositories[repo.id] = repo
                            }
                            if (pageNumber * PAGE_SIZE >= contents.total_count) break
                            pageNumber++
                        }
                    }
                    // If even the primary catalog is unreachable, fail into the snapshot
                    // fallback below instead of returning an empty list.
                    if (!mnnCatalogSeen) {
                        throw IllegalStateException("MNN catalog unavailable")
                    }

                    // 2. Explicit single repos from the remote list (built from their file list
                    //    since the catalog API has no per-repo lookup).
                    for (repoId in extraSources.repos) {
                        if (repositories.containsKey(repoId)) continue
                        val files = fetchFiles(client, gson, repoId) ?: continue
                        val total = files.sumOf { it.Size }
                        if (total <= 0L || total > MAX_FILE_SIZE_BYTES) continue
                        val signature = files.joinToString("|") { "${it.Name}:${it.Size}" }.hashCode().toString()
                        repositories[repoId] = MsRepository(repoId, lastModified = signature, fileSize = total)
                    }

                    val candidates = repositories.values.filter { it.isEligible(extraSources.excludedKeywords) }

                    // 3. Format checks via the repo file list, cached per revision.
                    val checks: HashMap<String, FormatCheck> = if (formatsFile.exists()) {
                        try {
                            gson.fromJson(formatsFile.readText(), FormatCheckMap::class.java)
                        } catch (e: Exception) {
                            Log.w(TAG, "unreadable format cache, re-validating", e)
                            FormatCheckMap()
                        }
                    } else {
                        FormatCheckMap()
                    }

                    val unknown = candidates.filter { checks[it.id]?.revision != it.lastModified }
                    if (unknown.isNotEmpty()) {
                        val semaphore = Semaphore(CHECK_CONCURRENCY)
                        val updated = Collections.synchronizedMap(HashMap<String, FormatCheck>())
                        coroutineScope {
                            unknown.map { repo ->
                                async {
                                    semaphore.withPermit {
                                        val supported = fetchSupported(client, gson, repo)
                                        if (supported != null) {
                                            updated[repo.id] = FormatCheck(repo.lastModified, supported)
                                        }
                                    }
                                }
                            }.awaitAll()
                        }
                        checks.putAll(updated)
                        try {
                            formatsFile.writeText(gson.toJson(checks))
                        } catch (e: Exception) {
                            Log.w(TAG, "failed to persist format checks", e)
                        }
                    }

                    // 4. Keep only candidates verified for the current revision. A repo whose
                    //    file-list request failed stays unverified and is retried next time.
                    val result = candidates.filter { repo ->
                        val check = checks[repo.id]
                        check != null && check.revision == repo.lastModified && check.supported
                    }.sortedWith(compareByDescending<MsRepository> { it.lastModified }.thenBy { it.id })

                    // 5. Persist the snapshot once every candidate has been verified.
                    if (result.isNotEmpty() && candidates.all { checks[it.id]?.revision == it.lastModified }) {
                        try {
                            snapshotFile.writeText(gson.toJson(result))
                        } catch (e: Exception) {
                            Log.w(TAG, "failed to persist snapshot", e)
                        }
                    }
                    Log.i(
                        TAG,
                        "ModelScope catalog: owners=${extraSources.owners.size + 1} total=$totalCount " +
                            "eligible=${candidates.size} runnable=${result.size}"
                    )
                    result
                } catch (e: Exception) {
                    Log.w(TAG, "ModelScope discovery failed, falling back to snapshot", e)
                    try {
                        val snapshotFile = File(File(context.filesDir, "modelscope_market"), SNAPSHOT_CACHE_FILE)
                        if (snapshotFile.exists()) {
                            val snapshot: List<MsRepository>? =
                                gson.fromJson(snapshotFile.readText(), MsRepositoryList::class.java)
                            if (!snapshot.isNullOrEmpty()) return@withLock snapshot
                        }
                    } catch (inner: Exception) {
                        Log.w(TAG, "snapshot fallback failed too", inner)
                    }
                    emptyList()
                }
            }
        }

    /** Remote-editable discovery sources: remote JSON first, then cache, then bundled asset. */
    private fun loadExtraSources(context: Context, client: OkHttpClient, gson: Gson): ExtraSources {
        for (url in EXTRA_SOURCES_REMOTE_URLS) {
            try {
                val body = getString(client, url) ?: continue
                val parsed = gson.fromJson(body, ExtraSources::class.java) ?: continue
                if (parsed.owners.isNullOrEmpty() && parsed.repos.isNullOrEmpty()) continue
                persistExtraSources(context, gson, parsed)
                return parsed
            } catch (e: Exception) {
                Log.w(TAG, "extra sources fetch failed: $url", e)
            }
        }
        try {
            val cacheFile = File(File(context.filesDir, "modelscope_market"), EXTRA_SOURCES_CACHE_FILE)
            if (cacheFile.exists()) {
                val parsed = gson.fromJson(cacheFile.readText(), ExtraSources::class.java)
                if (parsed != null) return parsed
            }
        } catch (e: Exception) {
            Log.w(TAG, "extra sources cache unreadable", e)
        }
        try {
            val text = context.assets.open(EXTRA_SOURCES_ASSET).bufferedReader().use { it.readText() }
            val parsed = gson.fromJson(text, ExtraSources::class.java)
            if (parsed != null) return parsed
        } catch (e: Exception) {
            Log.w(TAG, "bundled extra sources unreadable", e)
        }
        return ExtraSources(owners = listOf("huangzhengxiang"))
    }

    private fun persistExtraSources(context: Context, gson: Gson, sources: ExtraSources) {
        try {
            val cacheDir = File(context.filesDir, "modelscope_market").apply { mkdirs() }
            File(cacheDir, EXTRA_SOURCES_CACHE_FILE).writeText(gson.toJson(sources))
        } catch (e: Exception) {
            Log.w(TAG, "failed to persist extra sources", e)
        }
    }

    /** True when the repo contains a package layout the app can load; null when unknown. */
    private fun fetchSupported(client: OkHttpClient, gson: Gson, repo: MsRepository): Boolean? {
        val files = fetchFiles(client, gson, repo.id) ?: return null
        return supportsPackage(repo.name, files.map { it.Name }.toSet())
    }

    private fun fetchFiles(client: OkHttpClient, gson: Gson, repoId: String): List<FileEntry>? {
        return try {
            getJson(client, gson, FILES_URL.format(repoId), FileListResponse::class.java)?.Data?.Files
        } catch (e: Exception) {
            Log.w(TAG, "file list fetch failed for $repoId", e)
            null
        }
    }

    /** Match the packages loaded by the chat, Sana and GPU diffusion entry points. */
    private fun supportsPackage(name: String, files: Set<String>): Boolean {
        val lower = name.lowercase()
        return when {
            lower.contains("sana") ->
                listOf("llm.mnn", "connector.mnn", "vae_encoder.mnn", "transformer.mnn").all(files::contains)
            lower.contains("stable-diffusion") ->
                lower.contains("gpu") &&
                    listOf("text_encoder.mnn", "unet.mnn", "vae_decoder.mnn").all(files::contains)
            else -> files.contains("config.json") && files.contains("llm.mnn")
        }
    }

    private fun <T> getJson(client: OkHttpClient, gson: Gson, url: String, type: Class<T>): T? {
        val body = getString(client, url) ?: return null
        return try {
            gson.fromJson(body, type)
        } catch (e: Exception) {
            Log.w(TAG, "malformed JSON from $url", e)
            null
        }
    }

    private fun getString(client: OkHttpClient, url: String): String? {
        return try {
            val request = Request.Builder().url(url).header("Cache-Control", "no-cache").build()
            client.newCall(request).execute().use { response ->
                if (!response.isSuccessful) return null
                response.body?.string()
            }
        } catch (e: Exception) {
            Log.w(TAG, "request failed: $url", e)
            null
        }
    }
}
