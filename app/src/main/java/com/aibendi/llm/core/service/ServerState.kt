package com.aibendi.llm.core.service

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

/** Observable server state shared between the foreground service and the UI. */
data class ServerState(
    val running: Boolean = false,
    val loading: Boolean = false,
    val modelLoaded: Boolean = false,
    val modelName: String? = null,
    val port: Int = 8080,
    val lanEnabled: Boolean = false,
    val lanIp: String? = null,
    val error: String? = null,
) {
    /** Base URL for localhost (on-device apps). */
    val localUrl: String get() = "http://127.0.0.1:$port"

    /** Base URL for LAN clients (other devices). */
    val lanUrl: String? get() = lanIp?.let { "http://$it:$port" }
}

object ServerStateHolder {
    private val _state = MutableStateFlow(ServerState())
    val state: StateFlow<ServerState> = _state.asStateFlow()

    fun update(transform: (ServerState) -> ServerState) = _state.update(transform)
    fun reset() { _state.value = ServerState() }
}
