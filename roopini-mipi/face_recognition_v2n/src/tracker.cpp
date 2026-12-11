/***********************************************************************************************************************
* File Name    : tracker.cpp
* Description  : IoU association + sliding-window weighted vote + hysteresis.
*                Port of fr-main/core/tracker.py.
***********************************************************************************************************************/
#include "tracker.h"
#include <algorithm>
#include <map>

static const char* NAME_INIT = "...";

static float iou(const float* a, const float* b)
{
    float ix1 = std::max(a[0], b[0]), iy1 = std::max(a[1], b[1]);
    float ix2 = std::min(a[2], b[2]), iy2 = std::min(a[3], b[3]);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih; if (inter <= 0) return 0.0f;
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter);
}
static std::string rstripq(const std::string& s)
{ std::string r = s; while (!r.empty() && r.back()=='?') r.pop_back(); return r; }

void FaceTracker::Track::smooth(const TBox& nb, float a)
{
    float n[4] = { nb.x1, nb.y1, nb.x2, nb.y2 };
    for (int i = 0; i < 4; i++) bbox[i] = (float)((int)(a*n[i] + (1.0f-a)*bbox[i]));
}
void FaceTracker::Track::observe(const std::string& nm, float sim)
{
    window.push_back(std::make_pair(rstripq(nm), sim));
    while ((int)window.size() > TRACK_WINDOW) window.pop_front();
}
void FaceTracker::Track::decide()
{
    std::map<std::string,float> tot; std::map<std::string,int> cnt;
    for (auto& w : window) { if (w.first=="Unknown"||w.first==NAME_INIT) continue;
        tot[w.first]+=w.second; cnt[w.first]+=1; }
    if (tot.empty()) { name="Unknown"; confidence=0.0f; return; }
    std::string best; float bt=-1e9f;
    for (auto& kv:tot) if (kv.second>bt){bt=kv.second;best=kv.first;}
    std::string inc = rstripq(name);
    if (tot.count(inc) && best!=inc && tot[best] < tot[inc]*(1.0f+TRACK_SWITCH_MARGIN)) best=inc;
    float avg = tot[best]/std::max(1,cnt[best]); confidence=avg;
    if (cnt[best]>=TRACK_MIN_VOTES && avg>=SIM_THRESHOLD) { confirmed=best; name=best; }
    else if (confirmed==best && avg>=UNCERTAIN_THRESHOLD) name=best;
    else if (avg>=UNCERTAIN_THRESHOLD) name=best+"?";
    else { name="Unknown"; if (avg<UNCERTAIN_THRESHOLD) confirmed=""; }
}
bool FaceTracker::Track::is_known() const
{
    if (name=="Unknown"||name==NAME_INIT) return false;
    if (!name.empty() && name.back()=='?') return false;
    return true;
}

std::vector<TrackResult> FaceTracker::update(const std::vector<TBox>& dets, const std::vector<TObs>& obs_in)
{
    std::vector<TObs> obs = obs_in;
    if (obs.size() != dets.size()) obs.assign(dets.size(), TObs{"",0.0f,false});

    struct P { float iou; int di; int ti; };
    std::vector<P> pairs;
    for (size_t di=0; di<dets.size(); di++)
    {
        float d[4]={dets[di].x1,dets[di].y1,dets[di].x2,dets[di].y2};
        for (size_t ti=0; ti<tracks_.size(); ti++)
        { float v=iou(d,tracks_[ti].bbox); if (v>=TRACK_IOU) pairs.push_back({v,(int)di,(int)ti}); }
    }
    std::sort(pairs.begin(),pairs.end(),[](const P&a,const P&b){return a.iou>b.iou;});
    std::vector<char> ud(dets.size(),0), ut(tracks_.size(),0);
    for (auto& p:pairs)
    {
        if (ud[p.di]||ut[p.ti]) continue; ud[p.di]=1; ut[p.ti]=1;
        Track& t=tracks_[p.ti]; t.smooth(dets[p.di]); t.hits++; t.misses=0;
        if (obs[p.di].has_obs){ t.observe(obs[p.di].name,obs[p.di].sim); t.decide(); }
    }
    for (size_t di=0; di<dets.size(); di++)
    {
        if (ud[di]) continue;
        Track t; t.id=next_id_++; t.bbox[0]=dets[di].x1; t.bbox[1]=dets[di].y1;
        t.bbox[2]=dets[di].x2; t.bbox[3]=dets[di].y2; t.hits=1; t.misses=0;
        t.name=NAME_INIT; t.confidence=0.0f; t.confirmed="";
        if (obs[di].has_obs){ t.observe(obs[di].name,obs[di].sim); t.decide(); }
        tracks_.push_back(t);
    }
    for (size_t ti=0; ti<ut.size(); ti++) if (!ut[ti]) tracks_[ti].misses++;
    std::vector<Track> keep; keep.reserve(tracks_.size());
    for (auto& t:tracks_) if (t.misses<=TRACK_MAX_AGE) keep.push_back(t);
    tracks_.swap(keep);

    std::vector<Track*> cand;
    for (auto& t:tracks_) if (t.misses==0 || (t.is_known() && t.misses<=TRACK_COAST)) cand.push_back(&t);
    std::sort(cand.begin(),cand.end(),[](const Track*a,const Track*b){
        int sa=(a->misses==0),sb=(b->misses==0); if (sa!=sb) return sa>sb;
        if (a->hits!=b->hits) return a->hits>b->hits; return a->confidence>b->confidence; });
    std::vector<TrackResult> out;
    for (Track* t:cand)
    {
        bool dup=false;
        for (auto& k:out){ float kb[4]={k.x1,k.y1,k.x2,k.y2}; if (iou(t->bbox,kb)>0.5f){dup=true;break;} }
        if (dup) continue;
        out.push_back(TrackResult{t->bbox[0],t->bbox[1],t->bbox[2],t->bbox[3],t->name,t->confidence,t->is_known()});
    }
    return out;
}
