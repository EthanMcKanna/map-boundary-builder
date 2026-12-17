#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace boundary {

std::string facility_table(std::string_view input);

struct Place {
    std::string_view key, name, region, kind;
    int lon, lat, population;
};

struct Hit {
    int index;
    float cost;
};

// Four offsets fit in less space than four views per record.
// Materialize the views only for a hit. Indexing both ends of the key
// permits substitutions at either end without scanning the entire table.
class Gazetteer {
    struct Entry {
        uint32_t offset;
        uint16_t key_length, name_length, region_length, kind_length;
        int32_t lon, lat, population;
        int32_t prefix, suffix;
    };
    static constexpr int bins = 1 << 16;
    std::string pool;
    std::array<int, bins> first, last;
    std::vector<Entry> rows;
    std::array<std::vector<int>, 360> bands;
    void index(Entry entry);
    void unpack(std::string_view bytes);

  public:
    explicit Gazetteer(std::string_view table, bool packed = false);
    std::string pack() const;
    Gazetteer(const Gazetteer&) = delete;
    Gazetteer& operator=(const Gazetteer&) = delete;
    size_t size() const { return rows.size(); }
    Place at(int i) const;
    std::optional<Place> nearby(double lon, double lat) const;
    std::vector<Hit> local(std::string_view key, double lon, double lat, double radius,
                           bool fragments = false) const;
    std::vector<Hit> find(std::string_view key, bool approximate, bool anchored = false,
                          std::string_view region = {}, bool prefix = false, size_t max_hits = 0) const;
};

} // namespace boundary
