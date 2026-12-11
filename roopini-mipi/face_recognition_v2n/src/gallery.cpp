/***********************************************************************************************************************
* File Name    : gallery.cpp
* Description  : SQLite gallery. Table faces(id, name, dim, embedding BLOB).
*                Matching reproduces Q02 face.cpp: cosine similarity + normalised
*                euclidean distance; a person matches if cosine > TH_COSINE AND
*                euclidean < TH_EUCLID. 1:N -> best cosine among matching persons.
***********************************************************************************************************************/
#include "gallery.h"
#include <sqlite3.h>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cmath>

/* --- Q02 metrics (face.cpp) on raw embeddings --- */
static float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.empty() || b.empty() || a.size() != b.size()) return 0.0f;
    float dot = 0, n1 = 0, n2 = 0;
    for (size_t i = 0; i < a.size(); i++) { dot += a[i]*b[i]; n1 += a[i]*a[i]; n2 += b[i]*b[i]; }
    n1 = std::sqrt(n1); n2 = std::sqrt(n2);
    return (n1 != 0 && n2 != 0) ? dot / (n1 * n2) : 0.0f;
}
static float euclidean_norm(const std::vector<float>& a, const std::vector<float>& b)
{
    if (a.empty() || b.empty() || a.size() != b.size()) return 1e9f;
    double la = 0, lb = 0;
    for (size_t i = 0; i < a.size(); i++) { la += a[i]*a[i]; lb += b[i]*b[i]; }
    la = std::sqrt(la); lb = std::sqrt(lb);
    if (la == 0 || lb == 0) return 1e9f;
    float d = 0;
    for (size_t i = 0; i < a.size(); i++) { float diff = a[i]/la - b[i]/lb; d += diff*diff; }
    return std::sqrt(d);
}

Gallery::~Gallery() { if (db_) sqlite3_close((sqlite3*)db_); }

bool Gallery::open(const std::string& path)
{
    sqlite3* db = nullptr;
    if (sqlite3_open(path.c_str(), &db) != SQLITE_OK) { fprintf(stderr,"[ERROR] gallery db\n"); return false; }
    db_ = db;
    const char* ddl = "CREATE TABLE IF NOT EXISTS faces(id INTEGER PRIMARY KEY AUTOINCREMENT,"
                      "name TEXT NOT NULL, dim INTEGER NOT NULL, embedding BLOB NOT NULL);";
    if (sqlite3_exec(db, ddl, nullptr, nullptr, nullptr) != SQLITE_OK) return false;

    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, "SELECT name,dim,embedding FROM faces;", -1, &st, nullptr) == SQLITE_OK)
    {
        while (sqlite3_step(st) == SQLITE_ROW)
        {
            const char* nm = (const char*)sqlite3_column_text(st, 0);
            int d = sqlite3_column_int(st, 1);
            const void* blob = sqlite3_column_blob(st, 2);
            int nb = sqlite3_column_bytes(st, 2);
            if (!nm || d <= 0 || nb != (int)(d*sizeof(float))) continue;
            std::vector<float> e(d); memcpy(e.data(), blob, nb);
            names_.push_back(nm); embs_.push_back(std::move(e));
        }
        sqlite3_finalize(st);
    }
    printf("Gallery loaded: %zu embeddings, %zu persons\n", names_.size(), persons().size());
    return true;
}

MatchResult Gallery::match(const std::vector<float>& q) const
{
    MatchResult r{ "Unknown", 0.0f, false };
    float best_co = -1.0f;
    for (size_t i = 0; i < names_.size(); i++)
    {
        float co = cosine_similarity(embs_[i], q);
        float eu = euclidean_norm(embs_[i], q);
        if (co > TH_COSINE && eu < TH_EUCLID && co > best_co)   /* Q02 match rule */
        {
            best_co = co; r.name = names_[i]; r.confidence = co; r.is_known = true;
        }
    }
    if (!r.is_known)   /* remember best cosine even if below threshold (for display) */
    {
        for (size_t i = 0; i < names_.size(); i++)
        { float co = cosine_similarity(embs_[i], q); if (co > r.confidence) r.confidence = co; }
    }
    return r;
}

bool Gallery::enroll(const std::string& name, const std::vector<float>& emb)
{
    if (!db_ || emb.empty()) return false;
    sqlite3* db = (sqlite3*)db_;
    sqlite3_stmt* st = nullptr;
    if (sqlite3_prepare_v2(db, "INSERT INTO faces(name,dim,embedding) VALUES(?,?,?);", -1, &st, nullptr) != SQLITE_OK)
        return false;
    sqlite3_bind_text(st, 1, name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(st, 2, (int)emb.size());
    sqlite3_bind_blob(st, 3, emb.data(), emb.size()*sizeof(float), SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(st) == SQLITE_DONE);
    sqlite3_finalize(st);
    if (ok) { names_.push_back(name); embs_.push_back(emb);
        printf("Enrolled '%s' (gallery: %zu embeddings)\n", name.c_str(), names_.size()); }
    return ok;
}

std::vector<std::string> Gallery::persons() const
{
    std::vector<std::string> u;
    for (auto& n : names_) if (std::find(u.begin(),u.end(),n)==u.end()) u.push_back(n);
    return u;
}
