// teveration serve: an HTTP server for image generation front ends.
//
//   POST /v1/images/generations      OpenAI images API: {"prompt", "n", "seed"} -> {"data": [{"b64_json": PNG}]}
//   POST /v1/images/edits            {"image": base64, "task": hed|depth|colorize|anime|ghibli|watercolor, "prompt": caption, "seed"}
//   POST /v1/images/dense            {"image": base64} -> segmentation, depth and surface-normal views as PNG
//   POST /sdapi/v1/txt2img           the AUTOMATIC1111 API subset that Open WebUI and others use: {"prompt", "seed", "batch_size", "n_iter"}
//   GET  /v1/models, /sdapi/v1/sd-models, /sdapi/v1/options, /health
//
// One request runs at a time (one model in memory).
#include "png.h"
#include "runtime.h"
#include "util.h"

#include "cpp-httplib/httplib.h"
#include "nlohmann/json.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#include "stb/stb_image.h"

#include <ctime>
#include <mutex>

using json = nlohmann::ordered_json;

namespace tev {

static Image image_from_b64(std::string s) {
    const size_t comma = s.find("base64,");
    if (comma != std::string::npos) s = s.substr(comma + 7);            // a data URL
    const std::vector<uint8_t> bytes = base64_decode(s);
    int w, h, c;
    unsigned char * d = stbi_load_from_memory(bytes.data(), (int) bytes.size(), &w, &h, &c, 3);
    if (!d) fail("the image could not be decoded");
    Image im;
    im.width = w;
    im.height = h;
    im.rgb.assign(d, d + (size_t) w * h * 3);
    stbi_image_free(d);
    return im;
}

static std::string png_b64(const Image & im) { return base64(png_encode(im.rgb.data(), im.width, im.height)); }

int serve(Teveration & m, const std::string & host, int port) {
    httplib::Server srv;
    std::mutex mu;
    uint64_t counter = (uint64_t) time(nullptr);

    auto guarded = [&](const httplib::Request & req, httplib::Response & res, const std::function<json(const json &)> & fn) {
        try {
            const json body = req.body.empty() ? json::object() : json::parse(req.body);
            std::lock_guard<std::mutex> lock(mu);
            res.set_content(fn(body).dump(), "application/json");
        } catch (const std::exception & e) {
            res.status = 400;
            res.set_content(json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(), "application/json");
        }
    };
    auto seed_of = [&](const json & b) -> uint64_t {
        if (b.contains("seed") && b["seed"].is_number() && b["seed"].get<int64_t>() >= 0) return b["seed"].get<uint64_t>();
        return counter += 7919;                                          // no seed given: a new picture every time
    };

    srv.Get("/health", [](const httplib::Request &, httplib::Response & res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
    srv.Get("/v1/models", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(json{{"object", "list"}, {"data", {{{"id", "teveration-1"}, {"object", "model"}, {"owned_by", "DmitrofNET"}}}}}.dump(), "application/json");
    });
    srv.Post("/v1/images/generations", [&](const httplib::Request & req, httplib::Response & res) {
        guarded(req, res, [&](const json & b) {
            const std::string prompt = b.at("prompt").get<std::string>();
            const int n = std::max(1, std::min(8, b.value("n", 1)));
            const uint64_t seed = seed_of(b);
            json data = json::array();
            for (int i = 0; i < n; i++) data.push_back({{"b64_json", png_b64(m.text_to_image(prompt, seed + i))}, {"revised_prompt", prompt}});
            return json{{"created", (int64_t) time(nullptr)}, {"data", data}};
        });
    });
    srv.Post("/v1/images/edits", [&](const httplib::Request & req, httplib::Response & res) {
        guarded(req, res, [&](const json & b) {
            if (!m.vision) fail("the server was started without the vision tower (mmproj)");
            const Image out = m.image_to_image(image_from_b64(b.at("image").get<std::string>()), b.at("task").get<std::string>(),
                                               b.value("prompt", std::string()), seed_of(b));
            return json{{"created", (int64_t) time(nullptr)}, {"data", {{{"b64_json", png_b64(out)}}}}};
        });
    });
    srv.Post("/v1/images/dense", [&](const httplib::Request & req, httplib::Response & res) {
        guarded(req, res, [&](const json & b) {
            if (!m.vision) fail("the server was started without the vision tower (mmproj)");
            const Image pic = image_from_b64(b.at("image").get<std::string>());
            const DenseResult r = m.dense_predict(pic);
            const size_t px = (size_t) r.width * r.height;
            Image depth, normal;
            depth.width = normal.width = r.width;
            depth.height = normal.height = r.height;
            depth.rgb.resize(px * 3);
            normal.rgb.resize(px * 3);
            float lo = 1e9f, hi = 0;
            for (float d : r.depth) { lo = std::min(lo, d); hi = std::max(hi, d); }
            for (size_t i = 0; i < px; i++) {
                const uint8_t v = (uint8_t) (255 * (1 - (r.depth[i] - lo) / std::max(hi - lo, 1e-3f)));      // near is bright
                depth.rgb[i * 3] = depth.rgb[i * 3 + 1] = depth.rgb[i * 3 + 2] = v;
                for (int c = 0; c < 3; c++) normal.rgb[i * 3 + c] = (uint8_t) ((r.normal[i * 3 + c] + 1) * 127.5f);
            }
            return json{{"width", r.width}, {"height", r.height}, {"classes", m.net.dense_classes},
                        {"segmentation", base64(std::vector<uint8_t>(r.seg.begin(), r.seg.end()))},          // one class index per pixel
                        {"depth_min_m", lo}, {"depth_max_m", hi}, {"depth_png", png_b64(depth)}, {"normal_png", png_b64(normal)}};
        });
    });
    // AUTOMATIC1111 subset
    srv.Post("/sdapi/v1/txt2img", [&](const httplib::Request & req, httplib::Response & res) {
        guarded(req, res, [&](const json & b) {
            const std::string prompt = b.at("prompt").get<std::string>();
            const int n = std::max(1, std::min(8, b.value("batch_size", 1) * b.value("n_iter", 1)));
            const uint64_t seed = seed_of(b);
            json images = json::array();
            for (int i = 0; i < n; i++) images.push_back(png_b64(m.text_to_image(prompt, seed + i)));
            return json{{"images", images}, {"parameters", b}, {"info", json{{"seed", seed}, {"model", "teveration-1"}}.dump()}};
        });
    });
    srv.Get("/sdapi/v1/sd-models", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(json::array({{{"title", "teveration-1"}, {"model_name", "teveration-1"}}}).dump(), "application/json");
    });
    auto options = [](const httplib::Request &, httplib::Response & res) { res.set_content(json{{"sd_model_checkpoint", "teveration-1"}}.dump(), "application/json"); };
    srv.Get("/sdapi/v1/options", options);
    srv.Post("/sdapi/v1/options", options);

    fprintf(stderr, "teveration: serving on http://%s:%d  (OpenAI images API at /v1/images/generations)\n", host.c_str(), port);
    return srv.listen(host, port) ? 0 : 1;
}

}  // namespace tev
