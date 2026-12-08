#pragma once
// 极简 JSON 输出：只写、不读，没有第三方依赖。

#include <cmath>
#include <cstdio>
#include <string>

inline std::string jesc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += c;
                }
        }
    }
    return o;
}

class JsonObj {
  public:
    void str(const char* k, const std::string& v) { add(k, "\"" + jesc(v) + "\""); }
    void num(const char* k, long long v) { add(k, std::to_string(v)); }
    void boolean(const char* k, bool v) { add(k, v ? "true" : "false"); }
    void dbl(const char* k, double v, int prec = 3) {
        if (!std::isfinite(v)) { add(k, "null"); return; }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
        add(k, buf);
    }
    void raw(const char* k, const std::string& already_json) { add(k, already_json); }
    std::string dump() const { return "{" + body_ + "}"; }

  private:
    std::string body_;
    void add(const char* k, const std::string& v) {
        if (!body_.empty()) body_ += ",";
        body_ += "\"" + std::string(k) + "\":" + v;
    }
};
