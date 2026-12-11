#ifndef ZMQ_PUBLISHER_H
#define ZMQ_PUBLISHER_H

#include <string>
#include <vector>
#include <cerrno>
#include <cstdint>
#include <sstream>
#include <iomanip>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>

struct DetectionCoord {
    float x1, y1, x2, y2;
    float conf;
    std::string label;
    std::string color;
};

/*
 * Lightweight ZeroMQ (TCP PUB) Frame Publisher using raw POSIX sockets.
 * Uses ZeroMQ ZMTP 3.0 / 3.1 wire framing directly.
 * Zero external library dependencies (does not require libzmq headers or cross-compilation!).
 * Any ZeroMQ SUB client (like smartip_engine or Python ai_engine) receives messages transparently.
 */
class ZmqCoordPublisher {
public:
    ZmqCoordPublisher() : listen_fd_(-1), client_fd_(-1), enabled_(false) {}
    ~ZmqCoordPublisher() { close(); }

    bool init(int port = 5555) {
        listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            fprintf(stderr, "[WARN] ZmqCoordPublisher socket() failed\n");
            return false;
        }

        int opt = 1;
        setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        struct sockaddr_in addr;
        std::memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(port);

        if (bind(listen_fd_, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
            fprintf(stderr, "[WARN] ZmqCoordPublisher bind port %d failed (port busy?)\n", port);
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }

        if (listen(listen_fd_, 5) < 0) {
            fprintf(stderr, "[WARN] ZmqCoordPublisher listen failed\n");
            ::close(listen_fd_);
            listen_fd_ = -1;
            return false;
        }

        // Set non-blocking so it never stalls inference
        int flags = fcntl(listen_fd_, F_GETFL, 0);
        fcntl(listen_fd_, F_SETFL, flags | O_NONBLOCK);

        enabled_ = true;
        printf("[INFO] Coordinate publisher listening on tcp://0.0.0.0:%d for SmartIP engine\n", port);
        return true;
    }

    /* Intrusion message: same JSON as the R02_intrusion_detection_mipi reference. */
    void publish_coords(const std::string& lens,
                        const std::string& model,
                        int ml_w, int ml_h,
                        const std::vector<DetectionCoord>& coords,
                        int frame_cnt = 0, float fps = 0.0f,
                        int in_zone = 0, int total_events = 0) {
        std::ostringstream meta;
        meta << "\"in_zone\":" << in_zone << ","
             << "\"events\":" << total_events << ","
             << "\"intrusion_active\":" << (in_zone > 0 ? "true" : "false");
        publish(lens, model, ml_w, ml_h, coords, frame_cnt, fps, meta.str());
    }

    /* Any other application. extra_meta: additional "key":value pairs for overlay_meta. */
    void publish(const std::string& lens,
                 const std::string& model,
                 int ml_w, int ml_h,
                 const std::vector<DetectionCoord>& coords,
                 int frame_cnt, float fps,
                 const std::string& extra_meta) {
        if (!enabled_ || listen_fd_ < 0) return;

        check_connections();
        if (client_fd_ < 0) return;

        std::ostringstream ss;
        ss << "{\"lens\":\"" << json_escape(lens) << "\",\"model\":\"" << json_escape(model) << "\","
           << "\"ml_w\":" << ml_w << ",\"ml_h\":" << ml_h << ","
           << "\"coords\":[";

        for (size_t i = 0; i < coords.size(); i++) {
            if (i > 0) ss << ",";
            ss << "{\"bbox\":[" << coords[i].x1 << "," << coords[i].y1 << ","
               << coords[i].x2 << "," << coords[i].y2 << "],"
               << "\"conf\":" << std::fixed << std::setprecision(2) << coords[i].conf << ","
               << "\"class_name\":\"" << json_escape(coords[i].label) << "\","
               << "\"box_color\":\"" << coords[i].color << "\"}";
        }
        ss << "],";

        ss << "\"overlay_meta\":{"
           << "\"type\":\"" << json_escape(model) << "\","
           << "\"frame_count\":" << frame_cnt << ","
           << "\"fps\":" << std::fixed << std::setprecision(1) << fps;
        if (!extra_meta.empty()) ss << "," << extra_meta;
        ss << "}}";

        // ZMTP multipart message: Frame 1 (Topic, MORE) + Frame 2 (Payload)
        std::string message;
        append_zmtp_frame(message, "events/ai_coordinates", true);
        append_zmtp_frame(message, ss.str(), false);
        send_message(message);
    }

    void close() {
        if (client_fd_ >= 0) {
            ::close(client_fd_);
            client_fd_ = -1;
        }
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        enabled_ = false;
    }

private:
    void check_connections() {
        if (listen_fd_ < 0) return;
        struct sockaddr_in client_addr;
        socklen_t len = sizeof(client_addr);
        int new_fd = accept(listen_fd_, (struct sockaddr*)&client_addr, &len);
        if (new_fd >= 0) {
            if (client_fd_ >= 0) {
                ::close(client_fd_);
            }
            client_fd_ = new_fd;
            int flags = fcntl(client_fd_, F_GETFL, 0);
            fcntl(client_fd_, F_SETFL, flags | O_NONBLOCK);
            
            // Perform ZMTP 3.1 greeting handshake
            perform_zmtp_greeting(client_fd_);
            printf("[INFO] SmartIP engine subscriber connected for AI coordinates.\n");
        }
    }

    void perform_zmtp_greeting(int fd) {
        // ZMTP 3.0/3.1 Greeting: 64 bytes total
        // Signature: 0xFF, 8 zeros, 0x01
        uint8_t greeting[64];
        std::memset(greeting, 0, sizeof(greeting));
        greeting[0] = 0xFF;
        greeting[9] = 0x7F; // unversioned / revision
        greeting[10] = 3;   // version major
        greeting[11] = 1;   // version minor
        std::memcpy(&greeting[12], "NULL\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0", 20); // Mechanism NULL
        greeting[32] = 0;   // as-server = 0
        send(fd, greeting, 64, MSG_NOSIGNAL);

        // Send READY command: flag 0x04 (command), size 25
        // \x04\x19\x05READY\x0bSocket-Type\x00\x00\x00\x03PUB
        const uint8_t ready_cmd[] = {
            0x04, 0x19,
            0x05, 'R', 'E', 'A', 'D', 'Y',
            0x0B, 'S', 'o', 'c', 'k', 'e', 't', '-', 'T', 'y', 'p', 'e',
            0x00, 0x00, 0x00, 0x03, 'P', 'U', 'B'
        };
        send(fd, ready_cmd, sizeof(ready_cmd), MSG_NOSIGNAL);
    }

    static std::string json_escape(const std::string& text) {
        std::string out;
        for (char c : text) {
            if (c == '"' || c == '\\') out += '\\';
            if (static_cast<unsigned char>(c) >= 0x20) out += c;
        }
        return out;
    }

    // ZMTP frame: [flags (1 byte)][size (1 byte if < 256, else 8 bytes)][body]
    static void append_zmtp_frame(std::string& out, const std::string& data, bool has_more) {
        uint8_t flags = has_more ? 0x01 : 0x00;
        if (data.size() < 256) {
            out += static_cast<char>(flags);
            out += static_cast<char>(data.size());
        } else {
            out += static_cast<char>(flags | 0x02); // large frame flag
            for (int shift = 56; shift >= 0; shift -= 8) {
                out += static_cast<char>((static_cast<uint64_t>(data.size()) >> shift) & 0xFF);
            }
        }
        out += data;
    }

    // Sent in one call: a partly written message would break the ZMTP framing for the subscriber.
    void send_message(const std::string& message) {
        ssize_t sent = send(client_fd_, message.data(), message.size(), MSG_NOSIGNAL);
        if (sent == static_cast<ssize_t>(message.size())) return;
        if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return; // slow subscriber: drop
        ::close(client_fd_); // the subscriber reconnects by itself
        client_fd_ = -1;
    }

    int listen_fd_;
    int client_fd_;
    bool enabled_;
};

#endif // ZMQ_PUBLISHER_H
