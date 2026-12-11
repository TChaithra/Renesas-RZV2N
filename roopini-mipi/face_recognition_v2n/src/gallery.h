/***********************************************************************************************************************
* File Name    : gallery.h
* Description  : SQLite multi-person gallery + Q02-style matching (cosine + euclidean).
***********************************************************************************************************************/
#ifndef GALLERY_H
#define GALLERY_H

#include <string>
#include <vector>
#include "define.h"

typedef struct
{
    std::string name;
    float       confidence;   /* best cosine */
    bool        is_known;
} MatchResult;

class Gallery
{
public:
    Gallery() : db_(nullptr) {}
    ~Gallery();

    bool open(const std::string& path);                 /* create/load SQLite */
    MatchResult match(const std::vector<float>& q) const;   /* 1:N, Q02 metric */
    bool enroll(const std::string& name, const std::vector<float>& emb);
    size_t size() const { return names_.size(); }
    std::vector<std::string> persons() const;

private:
    void* db_;
    std::vector<std::string>        names_;
    std::vector<std::vector<float>> embs_;   /* raw 512-d embeddings */
};

#endif
