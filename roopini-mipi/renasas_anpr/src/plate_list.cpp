#include "plate_list.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>

#include "stabilizer.h"

namespace anpr
{

static int edit_distance(const std::string& left, const std::string& right, int cap)
{
    if (std::abs(static_cast<int>(left.size()) - static_cast<int>(right.size())) > cap)
    {
        return cap + 1;
    }
    std::vector<int> previous(right.size() + 1);
    for (std::size_t index = 0; index < previous.size(); ++index)
    {
        previous[index] = static_cast<int>(index);
    }
    for (std::size_t i = 1; i <= left.size(); ++i)
    {
        std::vector<int> current(right.size() + 1);
        current[0] = static_cast<int>(i);
        int row_best = current[0];
        for (std::size_t j = 1; j <= right.size(); ++j)
        {
            current[j] = std::min({previous[j] + 1,
                                   current[j - 1] + 1,
                                   previous[j - 1] + (left[i - 1] == right[j - 1] ? 0 : 1)});
            row_best = std::min(row_best, current[j]);
        }
        if (row_best > cap)
        {
            return cap + 1;
        }
        previous.swap(current);
    }
    return previous.back();
}

static bool matches(const std::string& plate, const std::unordered_set<std::string>& entries)
{
    if (entries.count(plate) != 0)
    {
        return true;
    }
    return std::any_of(entries.begin(), entries.end(), [&](const std::string& entry) {
        return edit_distance(plate, entry, 1) <= 1;
    });
}

PlateList::PlateList(const std::string& directory)
{
    whitelist_path_ = directory + "/whitelist.txt";
    blacklist_path_ = directory + "/blacklist.txt";
    load();
}

void PlateList::load()
{
    whitelist_.clear();
    blacklist_.clear();
    
    std::ifstream w_file(whitelist_path_);
    std::string line;
    while (std::getline(w_file, line)) {
        line = line.substr(0, line.find('#'));
        line = normalize_plate(line);
        if (!line.empty()) whitelist_.insert(line);
    }
    
    std::ifstream b_file(blacklist_path_);
    while (std::getline(b_file, line)) {
        line = line.substr(0, line.find('#'));
        line = normalize_plate(line);
        if (!line.empty()) blacklist_.insert(line);
    }
}

void PlateList::save() const
{
    std::ofstream w_file(whitelist_path_);
    for (const auto& plate : whitelist_) {
        w_file << plate << "\n";
    }
    
    std::ofstream b_file(blacklist_path_);
    for (const auto& plate : blacklist_) {
        b_file << plate << "\n";
    }
}

void PlateList::add_whitelist(const std::string& plate)
{
    const std::string normalized = normalize_plate(plate);
    if (normalized.empty()) return;
    blacklist_.erase(normalized);
    whitelist_.insert(normalized);
    save();
}

void PlateList::add_blacklist(const std::string& plate)
{
    const std::string normalized = normalize_plate(plate);
    if (normalized.empty()) return;
    whitelist_.erase(normalized);
    blacklist_.insert(normalized);
    save();
}

std::string PlateList::check(const std::string& plate) const
{
    const std::string normalized = normalize_plate(plate);
    if (matches(normalized, whitelist_)) return "whitelist";
    if (matches(normalized, blacklist_)) return "blacklist";
    return "unknown";
}

}  // namespace anpr
