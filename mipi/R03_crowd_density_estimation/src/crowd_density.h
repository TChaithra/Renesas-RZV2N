/***********************************************************************************************************************
* File Name    : crowd_density.h
* Version      : v1.00
* Description  : Crowd density estimation helpers for Renesas RZ/V DRP-AI sample.
***********************************************************************************************************************/

#ifndef CROWD_DENSITY_H
#define CROWD_DENSITY_H

#include "define.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <vector>

struct CrowdPerson
{
    int32_t track_id;
    float x1;
    float y1;
    float x2;
    float y2;
    float prob;
};

struct CrowdCell
{
    int32_t row;
    int32_t col;
};

enum class CrowdLevel
{
    Normal,
    Moderate,
    High
};

struct CrowdAnalysis
{
    std::vector<float> density_grid;
    std::vector<std::vector<CrowdCell>> hotspot_regions;
    float threshold;
    float crowd_pct;
    float peak_density;
    CrowdLevel level;

    CrowdAnalysis()
        : density_grid(CROWD_GRID_ROWS * CROWD_GRID_COLS, 0.0f),
          threshold(DENSITY_MODERATE / DENSITY_HIGH),
          crowd_pct(0.0f),
          peak_density(0.0f),
          level(CrowdLevel::Normal)
    {
    }
};

inline const char* crowd_level_name(CrowdLevel level)
{
    switch (level)
    {
        case CrowdLevel::High: return "HIGH";
        case CrowdLevel::Moderate: return "MODERATE";
        default: return "NORMAL";
    }
}

inline uint32_t crowd_level_color(CrowdLevel level)
{
    switch (level)
    {
        case CrowdLevel::High: return RED_DATA;
        case CrowdLevel::Moderate: return YELLOW_DATA;
        default: return GREEN_DATA;
    }
}

inline float crowd_iou(const CrowdPerson& a, const CrowdPerson& b)
{
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);
    if ((ix2 <= ix1) || (iy2 <= iy1)) return 0.0f;

    float inter = (ix2 - ix1) * (iy2 - iy1);
    float area_a = std::max(1.0f, (a.x2 - a.x1) * (a.y2 - a.y1));
    float area_b = std::max(1.0f, (b.x2 - b.x1) * (b.y2 - b.y1));
    return inter / std::max(1.0e-6f, area_a + area_b - inter);
}

inline void deduplicate_crowd_tracks(std::vector<CrowdPerson>& persons, float iou_threshold)
{
    if (persons.size() <= 1) return;

    std::sort(persons.begin(), persons.end(), [](const CrowdPerson& a, const CrowdPerson& b) {
        float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
        float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
        return area_a > area_b;
    });

    std::vector<CrowdPerson> filtered;
    for (const auto& person : persons)
    {
        bool duplicate = false;
        for (const auto& kept : filtered)
        {
            if (crowd_iou(person, kept) >= iou_threshold)
            {
                duplicate = true;
                break;
            }
        }
        if (!duplicate)
        {
            filtered.push_back(person);
        }
    }
    persons.swap(filtered);
}

class PerspectiveCalibrator
{
public:
    PerspectiveCalibrator()
        : frame_h(CROWD_FRAME_HEIGHT), band_h(std::max(1, CROWD_FRAME_HEIGHT / CALIB_BANDS)),
          bands(CALIB_BANDS), total(0), a(0.0f), b(CROWD_FRAME_HEIGHT * CALIB_DEFAULT_PERSON_FRAC),
          const_h(0.0f), has_const(false), ready(false), last_peak_density(0.0f)
    {
    }

    void update(const std::vector<CrowdPerson>& persons, int32_t height)
    {
        if ((height > 0) && (height != frame_h))
        {
            frame_h = height;
            band_h = std::max(1, frame_h / CALIB_BANDS);
        }

        for (const auto& person : persons)
        {
            float h = person.y2 - person.y1;
            if (h < 8.0f) continue;
            int32_t foot = std::min(frame_h - 1, std::max(0, (int32_t)person.y2));
            int32_t band = std::min(CALIB_BANDS - 1, foot / band_h);
            if ((int32_t)bands[band].size() >= CALIB_PER_BAND)
            {
                bands[band].pop_front();
            }
            bands[band].push_back(h);
            total++;
        }
    }

    void refit()
    {
        std::vector<float> ys;
        std::vector<float> hs;
        std::vector<float> ws;

        for (int32_t band = 0; band < CALIB_BANDS; band++)
        {
            if (bands[band].size() >= 3)
            {
                ys.push_back((band + 0.5f) * band_h);
                hs.push_back(median(bands[band]));
                ws.push_back((float)bands[band].size());
            }
        }

        has_const = !hs.empty();
        if (has_const)
        {
            std::vector<float> sorted = hs;
            std::sort(sorted.begin(), sorted.end());
            const_h = sorted[sorted.size() / 2];
        }

        bool enough = total >= CALIB_MIN_SAMPLES;
        if (enough && ((int32_t)ys.size() >= CALIB_MIN_BANDS))
        {
            weighted_line_fit(ys, hs, ws);
            ready = true;
        }
        else if (enough && has_const)
        {
            a = 0.0f;
            b = const_h;
            ready = true;
        }
        else
        {
            ready = false;
        }
    }

    float expected_height(float y) const
    {
        float h = (a * y) + b;
        return std::min((float)frame_h, std::max(8.0f, h));
    }

    float ppm(float y) const
    {
        return expected_height(y) / PERSON_REAL_HEIGHT_M;
    }

    std::string status() const
    {
        if (ready) return "calibrated";
        int32_t pct = std::min(99, (int32_t)((total * 100) / std::max(1, CALIB_MIN_SAMPLES)));
        return "refining " + std::to_string(pct) + "%";
    }

    float last_peak_density;

private:
    int32_t frame_h;
    int32_t band_h;
    std::vector<std::deque<float>> bands;
    int32_t total;
    float a;
    float b;
    float const_h;
    bool has_const;
    bool ready;

    static float median(const std::deque<float>& values)
    {
        std::vector<float> sorted(values.begin(), values.end());
        std::sort(sorted.begin(), sorted.end());
        size_t n = sorted.size();
        if (n == 0) return 0.0f;
        if ((n % 2) == 1) return sorted[n / 2];
        return 0.5f * (sorted[(n / 2) - 1] + sorted[n / 2]);
    }

    void weighted_line_fit(const std::vector<float>& xs, const std::vector<float>& ys, const std::vector<float>& ws)
    {
        double sw = 0.0;
        double sx = 0.0;
        double sy = 0.0;
        double sxx = 0.0;
        double sxy = 0.0;
        for (size_t i = 0; i < xs.size(); i++)
        {
            double w = ws[i];
            sw += w;
            sx += w * xs[i];
            sy += w * ys[i];
            sxx += w * xs[i] * xs[i];
            sxy += w * xs[i] * ys[i];
        }
        double denom = (sw * sxx) - (sx * sx);
        if (std::fabs(denom) < 1.0e-6)
        {
            a = 0.0f;
            b = has_const ? const_h : ((float)frame_h * CALIB_DEFAULT_PERSON_FRAC);
            return;
        }
        a = (float)(((sw * sxy) - (sx * sy)) / denom);
        b = (float)(((sy * sxx) - (sx * sxy)) / denom);
    }
};

inline void connected_regions(const std::vector<uint8_t>& mask, std::vector<std::vector<CrowdCell>>& regions)
{
    std::vector<uint8_t> visited(CROWD_GRID_ROWS * CROWD_GRID_COLS, 0);

    for (int32_t sr = 0; sr < CROWD_GRID_ROWS; sr++)
    {
        for (int32_t sc = 0; sc < CROWD_GRID_COLS; sc++)
        {
            int32_t start_idx = (sr * CROWD_GRID_COLS) + sc;
            if ((mask[start_idx] == 0) || visited[start_idx]) continue;

            std::vector<CrowdCell> region;
            std::vector<CrowdCell> stack = {{sr, sc}};
            while (!stack.empty())
            {
                CrowdCell cell = stack.back();
                stack.pop_back();
                if ((cell.row < 0) || (cell.row >= CROWD_GRID_ROWS) ||
                    (cell.col < 0) || (cell.col >= CROWD_GRID_COLS))
                {
                    continue;
                }
                int32_t idx = (cell.row * CROWD_GRID_COLS) + cell.col;
                if (visited[idx] || (mask[idx] == 0)) continue;

                visited[idx] = 1;
                region.push_back(cell);
                stack.push_back({cell.row - 1, cell.col});
                stack.push_back({cell.row + 1, cell.col});
                stack.push_back({cell.row, cell.col - 1});
                stack.push_back({cell.row, cell.col + 1});
            }

            if ((int32_t)region.size() >= CROWD_MIN_HOTSPOT_CELLS)
            {
                regions.push_back(region);
            }
        }
    }
}

inline CrowdAnalysis analyze_crowd_density(const std::vector<CrowdPerson>& persons, PerspectiveCalibrator& calib)
{
    CrowdAnalysis analysis;
    int32_t cell_w = std::max(1, CROWD_FRAME_WIDTH / CROWD_GRID_COLS);
    int32_t cell_h = std::max(1, CROWD_FRAME_HEIGHT / CROWD_GRID_ROWS);

    calib.update(persons, CROWD_FRAME_HEIGHT);
    calib.refit();

    float radius_m = CROWD_NEIGHBOR_RADIUS_M;
    float area_m2 = 3.14159265358979323846f * radius_m * radius_m;
    std::vector<float> density_grid(CROWD_GRID_ROWS * CROWD_GRID_COLS, 0.0f);

    if (!persons.empty())
    {
        std::vector<float> local_density(persons.size(), 0.0f);
        for (size_t i = 0; i < persons.size(); i++)
        {
            float fxi = 0.5f * (persons[i].x1 + persons[i].x2);
            float fyi = persons[i].y2;
            int32_t count = 0;
            for (size_t j = 0; j < persons.size(); j++)
            {
                float fxj = 0.5f * (persons[j].x1 + persons[j].x2);
                float fyj = persons[j].y2;
                float ppm_avg = std::max(1.0e-6f, 0.5f * (calib.ppm(fyi) + calib.ppm(fyj)));
                float dx = fxi - fxj;
                float dy = fyi - fyj;
                float dist_m = std::sqrt((dx * dx) + (dy * dy)) / ppm_avg;
                if (dist_m <= radius_m) count++;
            }
            local_density[i] = count / area_m2;
            analysis.peak_density = std::max(analysis.peak_density, local_density[i]);
        }

        for (size_t i = 0; i < persons.size(); i++)
        {
            float fx = 0.5f * (persons[i].x1 + persons[i].x2);
            float fy = persons[i].y2;
            int32_t gc = std::min(CROWD_GRID_COLS - 1, std::max(0, (int32_t)(fx / cell_w)));
            int32_t gr = std::min(CROWD_GRID_ROWS - 1, std::max(0, (int32_t)(fy / cell_h)));
            float val = local_density[i] / std::max(0.01f, DENSITY_HIGH);
            int32_t idx = (gr * CROWD_GRID_COLS) + gc;
            density_grid[idx] = std::max(density_grid[idx], val);
        }

        std::vector<float> dilated = density_grid;
        for (int32_t r = 0; r < CROWD_GRID_ROWS; r++)
        {
            for (int32_t c = 0; c < CROWD_GRID_COLS; c++)
            {
                float max_val = density_grid[(r * CROWD_GRID_COLS) + c];
                for (int32_t rr = std::max(0, r - 1); rr <= std::min(CROWD_GRID_ROWS - 1, r + 1); rr++)
                {
                    for (int32_t cc = std::max(0, c - 1); cc <= std::min(CROWD_GRID_COLS - 1, c + 1); cc++)
                    {
                        max_val = std::max(max_val, density_grid[(rr * CROWD_GRID_COLS) + cc]);
                    }
                }
                dilated[(r * CROWD_GRID_COLS) + c] = std::min(1.0f, std::max(0.0f, max_val));
            }
        }
        analysis.density_grid.swap(dilated);
    }

    calib.last_peak_density = analysis.peak_density;
    analysis.threshold = DENSITY_MODERATE / std::max(0.01f, DENSITY_HIGH);

    std::vector<uint8_t> crowd_mask(CROWD_GRID_ROWS * CROWD_GRID_COLS, 0);
    int32_t dense_count = 0;
    for (size_t i = 0; i < analysis.density_grid.size(); i++)
    {
        if (analysis.density_grid[i] >= analysis.threshold)
        {
            crowd_mask[i] = 1;
            dense_count++;
        }
    }

    if (analysis.peak_density >= DENSITY_HIGH)
    {
        analysis.level = CrowdLevel::High;
    }
    else if (analysis.peak_density >= DENSITY_MODERATE)
    {
        analysis.level = CrowdLevel::Moderate;
    }
    else
    {
        analysis.level = CrowdLevel::Normal;
    }

    connected_regions(crowd_mask, analysis.hotspot_regions);
    analysis.crowd_pct = ((float)dense_count / (CROWD_GRID_ROWS * CROWD_GRID_COLS)) * 100.0f;
    return analysis;
}

#endif /* CROWD_DENSITY_H */