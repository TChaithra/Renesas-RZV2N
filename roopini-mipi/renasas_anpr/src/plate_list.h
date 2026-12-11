#ifndef ANPR_PLATELIST_H
#define ANPR_PLATELIST_H

#include <string>
#include <unordered_set>

namespace anpr
{

class PlateList
{
public:
    PlateList(const std::string& directory = ".");
    
    void load();
    void save() const;

    void add_whitelist(const std::string& plate);
    void add_blacklist(const std::string& plate);
    
    /* Fuzzy matching (one edit) mirrors the ANPR reference; whitelist wins ties. */
    std::string check(const std::string& plate) const;
    
    std::unordered_set<std::string> get_whitelist() const { return whitelist_; }
    std::unordered_set<std::string> get_blacklist() const { return blacklist_; }

private:
    std::string whitelist_path_;
    std::string blacklist_path_;
    std::unordered_set<std::string> whitelist_;
    std::unordered_set<std::string> blacklist_;
};

}  // namespace anpr

#endif
