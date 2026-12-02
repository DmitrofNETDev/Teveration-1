// PNG encoding of 8-bit RGB pictures without a compression library (deflate with stored blocks), and base64.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tev {

inline uint32_t crc32_of(const uint8_t * p, size_t n) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        ready = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) crc = table[(crc ^ p[i]) & 255] ^ (crc >> 8);
    return ~crc;
}

inline std::vector<uint8_t> png_encode(const uint8_t * rgb, int w, int h) {
    std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    auto chunk = [&](const char * type, const std::vector<uint8_t> & data) {
        const uint32_t n = (uint32_t) data.size();
        for (int s = 24; s >= 0; s -= 8) out.push_back((uint8_t) (n >> s));
        std::vector<uint8_t> body(type, type + 4);
        body.insert(body.end(), data.begin(), data.end());
        out.insert(out.end(), body.begin(), body.end());
        const uint32_t c = crc32_of(body.data(), body.size());
        for (int s = 24; s >= 0; s -= 8) out.push_back((uint8_t) (c >> s));
    };
    std::vector<uint8_t> raw;
    raw.reserve((size_t) h * (w * 3 + 1));
    for (int y = 0; y < h; y++) {
        raw.push_back(0);                                           // filter: none
        raw.insert(raw.end(), rgb + (size_t) y * w * 3, rgb + (size_t) (y + 1) * w * 3);
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) { a = (a + v) % 65521; b = (b + a) % 65521; }
    for (size_t off = 0; off < raw.size(); off += 65535) {
        const size_t n = std::min<size_t>(65535, raw.size() - off);
        z.push_back(off + n == raw.size() ? 1 : 0);
        z.push_back((uint8_t) n);
        z.push_back((uint8_t) (n >> 8));
        z.push_back((uint8_t) ~n);
        z.push_back((uint8_t) (~n >> 8));
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
    }
    const uint32_t ad = (b << 16) | a;
    for (int s = 24; s >= 0; s -= 8) z.push_back((uint8_t) (ad >> s));
    chunk("IHDR", {(uint8_t) (w >> 24), (uint8_t) (w >> 16), (uint8_t) (w >> 8), (uint8_t) w,
                   (uint8_t) (h >> 24), (uint8_t) (h >> 16), (uint8_t) (h >> 8), (uint8_t) h, 8, 2, 0, 0, 0});
    chunk("IDAT", z);
    chunk("IEND", {});
    return out;
}

inline std::string base64(const std::vector<uint8_t> & d) {
    static const char * T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string s;
    s.reserve((d.size() + 2) / 3 * 4);
    for (size_t i = 0; i < d.size(); i += 3) {
        const uint32_t v = (uint32_t) d[i] << 16 | (i + 1 < d.size() ? (uint32_t) d[i + 1] << 8 : 0) | (i + 2 < d.size() ? d[i + 2] : 0);
        s += T[(v >> 18) & 63];
        s += T[(v >> 12) & 63];
        s += i + 1 < d.size() ? T[(v >> 6) & 63] : '=';
        s += i + 2 < d.size() ? T[v & 63] : '=';
    }
    return s;
}

inline std::vector<uint8_t> base64_decode(const std::string & s) {
    std::vector<uint8_t> out;
    uint32_t v = 0;
    int bits = 0;
    for (unsigned char c : s) {
        int d;
        if (c >= 'A' && c <= 'Z') d = c - 'A';
        else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
        else if (c >= '0' && c <= '9') d = c - '0' + 52;
        else if (c == '+' || c == '-') d = 62;
        else if (c == '/' || c == '_') d = 63;
        else continue;
        v = (v << 6) | (uint32_t) d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t) (v >> bits));
        }
    }
    return out;
}

}  // namespace tev
