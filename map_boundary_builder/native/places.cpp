#include "places.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace boundary {
namespace {

unsigned bucket(std::string_view s) {
    unsigned h = 0;
    for (unsigned char c : s)
        h = h * 131 + c;
    return h & 65535;
}

int number(std::string_view s) {
    int value;
    const char* end = s.data() + s.size();
    auto [p, ec] = std::from_chars(s.data(), end, value);
    if (ec != std::errc{} || p != end)
        throw std::invalid_argument("Invalid place coordinate");
    return value;
}

// If an OCR alphabet is missing a character, its entire UTF-8 sequence
// may be absent. The rest of the name must match literally.
bool dropped_glyphs(std::string_view key, std::string_view name) {
    if (name.size() <= key.size() || name.size() > key.size() + 8)
        return false;
    size_t j = 0, skipped = 0;
    for (unsigned char c : name) {
        if (c >= 128) {
            if ((c & 0xc0) != 0x80)
                ++skipped;
        } else if (j == key.size() || key[j++] != c)
            return false;
    }
    return j == key.size() && skipped <= 2;
}

// A second line may cross the middle or one end of a caption. Compare
// only the visible runs of ASCII letters. This test is reserved for a
// symbol whose position has already been predicted from three others.
bool partial_name(std::string_view key, std::string_view name) {
    if (name.size() < 5 || name.size() > 48)
        return false;
    auto ascii = [](unsigned char c) { return c < 128; };
    if (!std::all_of(key.begin(), key.end(), ascii))
        return false;
    if (!std::all_of(name.begin(), name.end(), ascii))
        return dropped_glyphs(key, name);

    // Use a single row of the longest common substring table.
    size_t run = 0, row[49] = {};
    for (char c : key) {
        for (size_t j = name.size(); j; --j) {
            row[j] = name[j - 1] == c ? row[j - 1] + 1 : 0;
            run = std::max(run, row[j]);
        }
    }
    size_t head = 0, tail = 0, shorter = std::min(key.size(), name.size());
    while (head < shorter && key[head] == name[head])
        ++head;
    while (head + tail < shorter && key[key.size() - tail - 1] == name[name.size() - tail - 1])
        ++tail;
    size_t letters = std::max(run, head + tail);
    return (run >= 4 || letters >= 5) && letters >= .43 * name.size() && letters >= .36 * key.size();
}

float substitution(char a, char b) {
    if (a == b)
        return 0;
    for (std::string_view confusions : {"il1", "o0", "s5", "b8", "g9", "z2", "uv", "ce"})
        if (confusions.find(a) != confusions.npos && confusions.find(b) != confusions.npos)
            return .38f;
    return 1;
}

// Damerau distance on normalized ASCII. UTF-8 keys remain available for
// exact matching. Never split a multibyte character into cheap substitutions.
float distance(std::string_view a, std::string_view b, float limit) {
    if (a == b)
        return 0;
    if (!limit || std::max(a.size(), b.size()) > 48 ||
        std::max(a.size(), b.size()) - std::min(a.size(), b.size()) > limit)
        return std::numeric_limits<float>::infinity();
    while (a.size() && b.size() && a.back() == b.back()) {
        a.remove_suffix(1);
        b.remove_suffix(1);
    }
    while (a.size() && b.size() && a.front() == b.front()) {
        a.remove_prefix(1);
        b.remove_prefix(1);
    }
    for (unsigned char c : a)
        if (c > 127)
            return std::numeric_limits<float>::infinity();
    for (unsigned char c : b)
        if (c > 127)
            return std::numeric_limits<float>::infinity();
    if (a.empty() || b.empty())
        return float(a.size() + b.size());
    if (a.size() == 1 && b.size() == 1)
        return substitution(a[0], b[0]);
    if ((a == "rn" && b == "m") || (a == "m" && b == "rn") || (a == "cl" && b == "d") ||
        (a == "d" && b == "cl"))
        return .55f;
    float d[3][49];
    for (unsigned j = 0; j <= b.size(); ++j)
        d[0][j] = float(j);
    for (unsigned i = 1; i <= a.size(); ++i) {
        auto prev = d[(i - 1) % 3], row = d[i % 3];
        float best = row[0] = float(i);
        for (unsigned j = 1; j <= b.size(); ++j) {
            row[j] =
                std::min({prev[j] + 1, row[j - 1] + 1, prev[j - 1] + substitution(a[i - 1], b[j - 1])});
            if (i > 1 && j > 1 && a[i - 2] == b[j - 1] && a[i - 1] == b[j - 2])
                row[j] = std::min(row[j], d[(i - 2) % 3][j - 2] + .8f);
            best = std::min(best, row[j]);
        }
        if (best > limit)
            return std::numeric_limits<float>::infinity();
    }
    return d[a.size() % 3][b.size()];
}

} // namespace

// Reindex the existing civic gazetteer by the name on the sign. The
// same town can occur in several states. Carry both through the search.
std::string facility_table(std::string_view rest) {
    std::string out;
    out.reserve(rest.size() * 2);
    auto coordinate = [](std::string_view field) {
        double v = std::stod(std::string(field));
        if (!std::isfinite(v) || std::abs(v) > 180)
            throw std::invalid_argument("Invalid civic coordinate");
        return std::to_string(std::lround(v * 1e5));
    };
    while (!rest.empty()) {
        std::string_view f[6];
        for (int j = 0; j < 6; ++j) {
            auto pos = rest.find(j == 5 ? '\n' : '\t');
            if (pos == rest.npos)
                throw std::invalid_argument("Incomplete civic record");
            f[j] = rest.substr(0, pos);
            rest.remove_prefix(pos + 1);
        }
        // Source titles are already lowercased. Suppress punctuation
        // that varies among OCR engines and school directories.
        std::string token;
        for (unsigned char c : f[3])
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
                token += c;
        if (token.size() < 4)
            continue;
        out += token + '\t';
        out += f[3];
        out += '\t' + coordinate(f[4]) + '\t' + coordinate(f[5]) + "\t0\t";
        out += f[0];
        out += '\t';
        out += f[1];
        out += '\n';
    }
    return out;
}

Gazetteer::Gazetteer(std::string_view data, bool packed) {
    if (data.size() > UINT32_MAX)
        throw std::length_error("Oversized place table");
    first.fill(-1);
    last.fill(-1);
    if (packed) {
        unpack(data);
        return;
    }
    pool.reserve(data.size());
    std::string_view rest(data);
    rows.reserve(std::count(data.begin(), data.end(), '\n'));
    while (!rest.empty()) {
        std::string_view f[7];
        for (int j = 0; j < 7; ++j) {
            auto pos = rest.find(j == 6 ? '\n' : '\t');
            if (pos == rest.npos)
                throw std::invalid_argument("Truncated place table");
            f[j] = rest.substr(0, pos);
            rest.remove_prefix(pos + 1);
        }
        if (f[0].size() < 3)
            continue;
        uint32_t offset = uint32_t(pool.size());
        for (int j : {0, 1, 5, 6}) {
            if (f[j].size() > UINT16_MAX)
                throw std::length_error("Oversized place field");
            pool.append(f[j]);
        }
        index({offset, uint16_t(f[0].size()), uint16_t(f[1].size()), uint16_t(f[5].size()),
               uint16_t(f[6].size()), number(f[2]), number(f[3]), number(f[4]), 0, 0});
    }
}

void Gazetteer::index(Entry e) {
    const char* key = pool.data() + e.offset;
    auto& head = first[bucket({key, 3})];
    auto& tail = last[bucket({key + e.key_length - 3, 3})];
    e.prefix = head;
    e.suffix = tail;
    head = tail = int(rows.size());
    rows.push_back(e);
    if (e.lat >= -9000000 && e.lat < 9000000)
        bands[(e.lat + 9000000) / 50000].push_back(head);
}

// The optional on-disk index contains only fixed-size numeric fields and
// a string pool. Rebuild posting lists locally so no file-provided link
// or pointer is ever followed. A different format can fall back to TSV.
std::string Gazetteer::pack() const {
    static_assert(offsetof(Entry, prefix) == 24);
    if constexpr (std::endian::native != std::endian::little)
        throw std::invalid_argument("Expected little endian");
    std::string result;
    uint32_t count = uint32_t(rows.size());
    result.reserve(4 + count * size_t(24) + pool.size());
    result.append(reinterpret_cast<const char*>(&count), 4);
    for (const auto& row : rows)
        result.append(reinterpret_cast<const char*>(&row), 24);
    result.append(pool);
    return result;
}

void Gazetteer::unpack(std::string_view bytes) {
    if (std::endian::native != std::endian::little || bytes.size() < 4)
        throw std::invalid_argument("Invalid place index");
    uint32_t count;
    std::memcpy(&count, bytes.data(), 4);
    bytes.remove_prefix(4);
    if (count > 2000000 || count > bytes.size() / 24)
        throw std::invalid_argument("Invalid place count");
    pool.assign(bytes.substr(24 * count));
    rows.reserve(count);
    size_t end = 0;
    for (size_t i = 0; i < count; ++i) {
        Entry e{};
        std::memcpy(&e, bytes.data() + 24 * i, 24);
        if (e.key_length < 3 || e.offset != end)
            throw std::invalid_argument("Invalid place key");
        end += e.key_length + e.name_length + e.region_length + e.kind_length;
        if (end > pool.size() || e.lon < -18000000 || e.lon > 18000000 || e.lat < -9000000 ||
            e.lat > 9000000)
            throw std::invalid_argument("Invalid place record");
        index(e);
    }
    if (end != pool.size())
        throw std::invalid_argument("Invalid place strings");
}

Place Gazetteer::at(int i) const {
    const auto& e = rows[i];
    const char* key = pool.data() + e.offset;
    const char* name = key + e.key_length;
    const char* region = name + e.name_length;
    const char* kind = region + e.region_length;
    return {{key, e.key_length},
            {name, e.name_length},
            {region, e.region_length},
            {kind, e.kind_length},
            e.lon,
            e.lat,
            e.population};
}

// Name a view that already has coordinates. This must never vote for a
// camera. Eighteen km is less than one half-degree latitude strip.
std::optional<Place> Gazetteer::nearby(double lon, double lat) const {
    if (!(std::abs(lon) <= 180 && std::abs(lat) < 85.051129))
        return {};
    const double factor = std::cos(lat * std::numbers::pi / 180.);
    double best = 1e9;
    std::optional<Place> town;
    int band = int(2 * (90 + lat));
    for (int strip = band - 1; strip <= band + 1; ++strip)
        for (int i : bands[strip]) {
            const auto& p = rows[i];
            const double dy = (p.lat * 1e-5 - lat) * 111.;
            if (std::abs(dy) > 18 || p.population < 1000)
                continue;
            const double dx = std::remainder(p.lon * 1e-5 - lon, 360.) * 111. * factor;
            const double distance2 = dx * dx + dy * dy;
            if (distance2 > 18 * 18)
                continue;
            // Prefer a familiar city over a small residential subdivision
            // at comparable distance from the cluster (in km).
            const double score = (distance2 + 16.) / std::sqrt(std::min(p.population, 250000));
            if (score < best) {
                best = score;
                town = at(i);
            }
        }
    return town;
}

// A tentative projection can tell us where an unreadable caption
// should be. Restrict spelling comparisons to its geographic window.
// "radius" is in projected metres, so the longitude bound also provides
// a conservative bound on latitude at every supported zoom.
std::vector<Hit> Gazetteer::local(std::string_view key, double lon, double lat, double radius,
                                  bool fragments) const {
    if (!(std::abs(lon) <= 180 && std::abs(lat) < 85.051129 && radius > 0 && radius <= 15000) ||
        key.size() < (fragments ? 4 : 5) || key.size() > 48)
        return {};
    double delta = radius / 111319.49079327357;
    const int lo = int((lat - delta + 90) * 2), hi = int((lat + delta + 90) * 2);
    std::vector<Hit> out;
    for (int j = lo; j <= hi; ++j) {
        for (int id : bands[j]) {
            const auto& e = rows[id];
            if (std::abs(e.lon * 1e-5 - lon) > delta || std::abs(e.lat * 1e-5 - lat) > delta)
                continue;
            std::string_view name(pool.data() + e.offset, e.key_length);
            float max_cost = std::min(5.f, .40f * std::min(key.size(), name.size()));
            float d = distance(key, name, max_cost);
            if (fragments && d > max_cost && partial_name(key, name))
                d = std::min(max_cost, float(name.size() * .24));
            if (d <= max_cost)
                out.push_back({id, d});
            if (out.size() > 16)
                return {};
        }
    }
    return out;
}

std::vector<Hit> Gazetteer::find(std::string_view key, bool approximate, bool anchored,
                                 std::string_view region, bool prefix, size_t max_hits) const {
    std::vector<Hit> result;
    if (key.size() < 3 || key.size() > 80)
        return result;
    float limit = !approximate || key.size() < 5 ? 0 : key.size() < 10 ? 1 : 1.65f;
    // Two missing letters are too weak to locate a map. Permit them on
    // a long name if an independent camera will check its coordinates.
    if (anchored && approximate && key.size() >= 10)
        limit = 2;
    int a = first[bucket(key.substr(0, 3))];
    int b = !limit ? -1 : last[bucket(key.substr(key.size() - 3))];
    // Merge two descending posting lists, visiting each record once.
    while (a >= 0 || b >= 0) {
        int i = std::max(a, b);
        auto& entry = rows[i];
        if (i == a)
            a = entry.prefix;
        if (i == b)
            b = entry.suffix;
        // Filter before truncation. "Lincoln Elementary" can have hundreds
        // of locations nationwide, but only one in a particular district.
        if (!region.empty() && at(i).region != region)
            continue;
        std::string_view word(pool.data() + entry.offset, entry.key_length);
        if (prefix && word.size() > key.size() && word.starts_with(key)) {
            result.push_back({i, .25f});
            continue;
        }
        float cost = distance(key, word, limit);
        if (limit && anchored && cost > limit && dropped_glyphs(key, word))
            cost = limit;
        if (cost <= limit)
            result.push_back({i, cost});
    }
    std::stable_sort(result.begin(), result.end(), [&](const Hit& a, const Hit& b) {
        if (a.cost != b.cost)
            return a.cost < b.cost;
        return rows[a.index].population > rows[b.index].population;
    });
    size_t cap = max_hits ? std::min<size_t>(max_hits, 512) : (prefix ? 256 : 48);
    if (result.size() > cap)
        result.resize(cap);
    return result;
}

} // namespace boundary
