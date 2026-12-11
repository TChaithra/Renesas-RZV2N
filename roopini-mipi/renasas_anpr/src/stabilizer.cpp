#include "stabilizer.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <regex>

namespace anpr
{

std::string normalize_plate(const std::string& text)
{
    std::string normalized;
    normalized.reserve(text.size());
    for (unsigned char character : text)
    {
        if (std::isalnum(character) != 0)
        {
            normalized.push_back(static_cast<char>(std::toupper(character)));
        }
    }
    return normalized;
}

bool is_valid_indian_plate(const std::string& text)
{
    static const std::regex state_format("^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{1,4}$");
    static const std::regex bharat_format("^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$");
    const std::string normalized = normalize_plate(text);
    return std::regex_match(normalized, state_format) ||
           std::regex_match(normalized, bharat_format);
}

std::string OcrStabilizer::vote(const std::vector<Read>& reads)
{
    if (reads.empty())
    {
        return {};
    }
    std::vector<Read> sharpest = reads;
    std::stable_sort(sharpest.begin(), sharpest.end(), [](const Read& left, const Read& right) {
        return left.plate_width > right.plate_width;
    });
    if (sharpest.size() > 2)
    {
        sharpest.resize(2);
    }

    std::map<std::size_t, float> length_weights;
    for (const Read& read : sharpest)
    {
        length_weights[read.text.size()] += read.plate_width;
    }
    const auto length = std::max_element(length_weights.begin(), length_weights.end(),
        [](const auto& left, const auto& right) { return left.second < right.second; });
    if (length == length_weights.end() || length->first == 0)
    {
        return {};
    }

    std::string result;
    result.reserve(length->first);
    for (std::size_t position = 0; position < length->first; ++position)
    {
        std::map<char, float> weights;
        for (const Read& read : sharpest)
        {
            if (read.text.size() == length->first)
            {
                weights[read.text[position]] += read.plate_width;
            }
        }
        const auto selected = std::max_element(weights.begin(), weights.end(),
            [](const auto& left, const auto& right) { return left.second < right.second; });
        if (selected == weights.end())
        {
            return {};
        }
        result.push_back(selected->first);
    }
    return is_valid_indian_plate(result) ? result : std::string{};
}

void OcrStabilizer::observe(int track_id,
                            const std::string& raw_text,
                            float confidence,
                            std::uint64_t frame_index,
                            float plate_width)
{
    last_frame_[track_id] = frame_index;
    if (confirmed_.count(track_id) != 0 || confidence < OCR_MIN_CONFIDENCE)
    {
        return;
    }
    const std::string text = normalize_plate(raw_text);
    if (!is_valid_indian_plate(text))
    {
        return;
    }
    reads_[track_id].push_back({text, std::max(1.0F, plate_width)});
    
    // Keep a sliding window of the last 15 reads for continuous voting
    if (reads_[track_id].size() > 15) {
        reads_[track_id].erase(reads_[track_id].begin());
    }

    const std::string voted = vote(reads_.at(track_id));
    if (voted.empty())
    {
        return;
    }
    provisional_[track_id] = voted;
    if (static_cast<int>(reads_.at(track_id).size()) >= OCR_REQUIRED_READS)
    {
        // Continuously update the confirmed text with the best voted string
        confirmed_[track_id] = voted;
    }
}

std::pair<std::string, bool> OcrStabilizer::plate_for(int track_id) const
{
    const auto confirmed = confirmed_.find(track_id);
    if (confirmed != confirmed_.end())
    {
        return {confirmed->second, true};
    }
    const auto provisional = provisional_.find(track_id);
    return provisional == provisional_.end()
        ? std::make_pair(std::string{}, false)
        : std::make_pair(provisional->second, false);
}

bool OcrStabilizer::should_ocr(int track_id) const
{
    const auto attempts = attempts_.find(track_id);
    // Remove the stop-on-confirmed logic to allow continuous recognition.
    // Allow up to 100 attempts (300 frames) per vehicle to prevent infinite tracking ghosting.
    return attempts == attempts_.end() || attempts->second < 100;
}

void OcrStabilizer::note_submit(int track_id)
{
    ++attempts_[track_id];
}

void OcrStabilizer::prune(std::uint64_t frame_index)
{
    std::vector<int> expired;
    for (const auto& item : last_frame_)
    {
        if (frame_index > item.second && frame_index - item.second > TRACK_STATE_TTL_FRAMES)
        {
            expired.push_back(item.first);
        }
    }
    for (int track_id : expired)
    {
        reads_.erase(track_id);
        provisional_.erase(track_id);
        confirmed_.erase(track_id);
        attempts_.erase(track_id);
        last_frame_.erase(track_id);
    }
}

void OcrStabilizer::reset()
{
    reads_.clear();
    provisional_.clear();
    confirmed_.clear();
    attempts_.clear();
    last_frame_.clear();
}

}  // namespace anpr
