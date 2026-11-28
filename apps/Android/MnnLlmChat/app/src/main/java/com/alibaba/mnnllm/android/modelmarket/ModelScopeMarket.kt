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
 * Discovers runnable models published under the MNN organization on ModelScope at runtime,
 * so newly released models appear in the market without waiting for a market-config update.
 *
 * Port of the iOS ModelScopeMarket (alibaba/MNN PR #5132):
 *  - paginate the openapi catalog for owner=MNN
 *  - keep eligible repositories (not gated, <= 16GB, no -npu/-opencl suffix)
 *  - validate package layout via the repo file list, cached per revision
 *  - persist a snapshot of the last good result and fall back to it when offline
 */
object ModelScopeMarket {

    private const val TAG = "ModelScopeMarket"
    private const val CATALOG_URL = "https://modelscope.cn/openapi/v1/models"
    private const val FILES_URL = "https://modelscope.cn/api/v1/models/%s/repo/files?Root=&Revision=master"
    private const val PAGE_SIZE = 50
    private const val MAX_PAGES = 20
    private const val MAX_FILE_SIZE_BYTES = 16L * 1024 * 1024 * 1024
    private const val CHECK_CONCURRENCY = 4
    private const val FORMATS_CACHE_FILE = "ms_formats_v1.json"
    private const val SNAPSHOT_CACHE_FILE = "ms_catalog_v1.json"
    private val EXCLUDED_SUFFIXES = listOf("-npu", "-opencl")
    private val discoverMutex = Mutex()

    data class MsRepository(
        val id: String,
        @SerializedName("last_modified") val lastModified: String = "",
        @SerializedName("file_size") val fileSize: Long = 0L,
        val gated: Boolean = false
    ) {
        val name: String
            get() = if (id.startsWith("MNN/")) id.removePrefix("MNN/") else id

        /** Mirrors the iOS eligibility filter, deliberately generous. */
        val eligible: Boolean
            get() {
                if (!id.startsWith("MNN/") || name.isEmpty() || name == "." || name == "..") return false
                if (gated) return false
                if (fileSize <= 0L || fileSize > MAX_FILE_SIZE_BYTES) return false
                val lower = name.lowercase()
                return EXCLUDED_SUFFIXES.none { lower.endsWith(it) }
            }

        /** Rough parameter-count estimate from package size (INT4 is about 0.5 bytes per param). */
        val estimatedParamsB: Double
            get() = kotlin.math.round(fileSize * 2.0 / 1e9 * 10.0) / 10.0
    }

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

    private class FileEntry(val Name: String = "")

    private class FileListData(val Files: List<FileEntry> = emptyList())

    private class FileListResponse(val Data: FileListData? = null)

    /**
     * Returns the currently runnable MNN-org repositories, sorted by id.
     * Never throws: on failure it returns the persisted snapshot, else an empty list.
     */
    suspend fun discover(context: Context, client: OkHttpClient, gson: Gson): List<MsRepository> =
        withContext(Dispatchers.IO) {
            // Serialize concurrent callers (background refresh and market load) so we
            // don't issue two overlapping catalog downloads.
            discoverMutex.withLock {
                try {
                val cacheDir = File(context.filesDir, "modelscope_market").apply { mkdirs() }
                val formatsFile = File(cacheDir, FORMATS_CACHE_FILE)
                val snapshotFile = File(cacheDir, SNAPSHOT_CACHE_FILE)

                // 1. Catalog: paginate the openapi list for owner=MNN.
                val repositories = LinkedHashMap<String, MsRepository>()
                var pageNumber = 1
                var totalCount = 0
                while (pageNumber <= MAX_PAGES) {
                    val url = "$CATALOG_URL?owner=MNN&page_size=$PAGE_SIZE&page_number=$pageNumber"
                    val page = getJson(client, gson, url, CatalogPage::class.java)
                        ?: throw IllegalStateException("catalog page $pageNumber request failed")
                    val contents = page.data ?: throw IllegalStateException("catalog page $pageNumber malformed")
                    if (contents.page_number != pageNumber) {
                        throw IllegalStateException("catalog page $pageNumber out of order")
                    }
                    totalCount = contents.total_count
                    contents.models?.forEach { if (it.eligible) repositories[it.id] = it }
                    if (pageNumber * PAGE_SIZE >= totalCount) break
                    pageNumber++
                }

                val candidates = repositories.values.filter { it.eligible }

                // 2. Format checks via the repo file list, cached per revision.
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

                // 3. Keep only candidates verified for the current revision. A repo whose
                //    file-list request failed stays unverified and is retried next time.
                val result = candidates.filter { repo ->
                    val check = checks[repo.id]
                    check != null && check.revision == repo.lastModified && check.supported
                }.sortedBy { it.id }

                // 4. Persist the snapshot once every candidate has been verified.
                if (candidates.all { checks[it.id]?.revision == it.lastModified }) {
                    try {
                        snapshotFile.writeText(gson.toJson(result))
                    } catch (e: Exception) {
                        Log.w(TAG, "failed to persist snapshot", e)
                    }
                }
                Log.i(TAG, "ModelScope catalog: total=$totalCount eligible=${candidates.size} runnable=${result.size}")
                result
            } catch (e: Exception) {
                Log.w(TAG, "ModelScope discovery failed, falling back to snapshot", e)
                try {
                    val snapshotFile = File(File(context.filesDir, "modelscope_market"), SNAPSHOT_CACHE_FILE)
                    if (snapshotFile.exists()) {
                        val snapshot: List<MsRepository>? =
                            gson.fromJson(snapshotFile.readText(), MsRepositoryList::class.java)
                        if (!snapshot.isNullOrEmpty()) return@withContext snapshot
                    }
                } catch (inner: Exception) {
                    Log.w(TAG, "snapshot fallback failed too", inner)
                }
                emptyList()
                }
            }
        }

    /** True when the repo contains a package layout the app can load; null when unknown. */
    private fun fetchSupported(client: OkHttpClient, gson: Gson, repo: MsRepository): Boolean? {
        return try {
            val response = getJson(client, gson, FILES_URL.format(repo.id), FileListResponse::class.java)
                ?: return null
            val files = response.Data?.Files?.map { it.Name }?.toSet() ?: return null
            supportsPackage(repo.name, files)
        } catch (e: Exception) {
            Log.w(TAG, "file list fetch failed for ${repo.id}", e)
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
        return try {
            val request = Request.Builder().url(url).header("Cache-Control", "no-cache").build()
            client.newCall(request).execute().use { response ->
                if (!response.isSuccessful) return null
                val body = response.body?.string() ?: return null
                gson.fromJson(body, type)
            }
        } catch (e: Exception) {
            Log.w(TAG, "request failed: $url", e)
            null
        }
    }
}
