#ifndef ANPR_STABILIZER_H
#define ANPR_STABILIZER_H

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "define.h"

namespace anpr
{

std::string normalize_plate(const std::string& text);
bool is_valid_indian_plate(const std::string& text);

class OcrStabilizer
{
public:
    void observe(int track_id,
                 const std::string& raw_text,
                 float confidence,
                 std::uint64_t frame_index,
                 float plate_width);
    std::pair<std::string, bool> plate_for(int track_id) const;
    bool should_ocr(int track_id) const;
    void note_submit(int track_id);
    void prune(std::uint64_t frame_index);
    void reset();

private:
    struct Read
    {
        std::string text;
        float plate_width = 1.0F;
    };

    static std::string vote(const std::vector<Read>& reads);

    std::unordered_map<int, std::vector<Read>> reads_;
    std::unordered_map<int, std::string> provisional_;
    std::unordered_map<int, std::string> confirmed_;
    std::unordered_map<int, int> attempts_;
    std::unordered_map<int, std::uint64_t> last_frame_;
};

}  // namespace anpr

#endif  // ANPR_STABILIZER_H
