// Included after FSSDM's protocol counters are defined.
struct StudyWindow {
    std::chrono::steady_clock::time_point start;
    u64 sent = 0, received = 0, key_ms = 0, send_calls = 0, recv_calls = 0;
};
static StudyWindow study_window;

static void study_start() {
    if (party == DEALER) return;
    peer->sync();
    study_window.sent = peer->bytesSent();
    study_window.received = peer->bytesReceived();
    study_window.send_calls = peer->roundsSent();
    study_window.recv_calls = peer->roundsReceived();
    study_window.key_ms = current_key_read_ms();
    study_window.start = std::chrono::steady_clock::now();
}

static void study_finish(const char *scope) {
    if (party == DEALER) return;
    auto end = std::chrono::steady_clock::now();
    double wall = std::chrono::duration<double, std::milli>(end - study_window.start).count();
    u64 sent = peer->bytesSent() - study_window.sent;
    u64 received = peer->bytesReceived() - study_window.received;
    u64 key_ms = current_key_read_ms() - study_window.key_ms;
    std::cout << std::fixed << std::setprecision(6) << "FDM_MEASURE " << scope
              << " wall_ms=" << wall << " key_ms=" << key_ms << " tx=" << sent
              << " rx=" << received << std::endl;
    std::cout << "FDM_ENDPOINT " << scope << " sent=" << (peer->roundsSent() - study_window.send_calls)
              << " received=" << (peer->roundsReceived() - study_window.recv_calls) << std::endl;
}
