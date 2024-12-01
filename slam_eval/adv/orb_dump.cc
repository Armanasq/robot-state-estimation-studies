// ORB-SLAM3 stereo driver that dumps internals per frame for visualisation (does not modify the ORB-SLAM3 tree).
// usage: orb_dump <vocab> <yaml> <seq_dir (image_0/ image_1/ times.txt)> <out_dir>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <map>
#include <chrono>
#include <unistd.h>
#include <opencv2/core/core.hpp>
#include <System.h>
#include <MapPoint.h>
using namespace std;

int main(int argc, char** argv) {
    if (argc != 5) { cerr << "usage: orb_dump vocab yaml seq out\n"; return 1; }
    string seq = argv[3], out = argv[4];
    vector<double> ts; { ifstream f(seq + "/times.txt"); double t; while (f >> t) ts.push_back(t); }
    int n = ts.size();
    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::STEREO, false);
    ofstream fr(out + "/orb_frames.txt"); fr << setprecision(9);
    map<long unsigned, Eigen::Vector3f> allmp;   // latest world position of every map point ever tracked
    vector<double> tt(n);
    for (int i = 0; i < n; i++) {
        char nm[32]; snprintf(nm, sizeof nm, "/%06d.png", i);
        cv::Mat L = cv::imread(seq + "/image_0" + nm, cv::IMREAD_UNCHANGED), R = cv::imread(seq + "/image_1" + nm, cv::IMREAD_UNCHANGED);
        auto t1 = chrono::steady_clock::now();
        Sophus::SE3f Tcw = SLAM.TrackStereo(L, R, ts[i]);
        auto t2 = chrono::steady_clock::now();
        tt[i] = chrono::duration<double>(t2 - t1).count();
        // ---- dump (outside the timed region) ----
        vector<cv::KeyPoint> kps = SLAM.GetTrackedKeyPointsUn(); vector<ORB_SLAM3::MapPoint*> mps = SLAM.GetTrackedMapPoints();
        Eigen::Matrix<float, 3, 4> M = Tcw.matrix3x4();   // T_cam_world
        fr << "F " << i << " " << SLAM.GetTrackingState() << " " << tt[i] << " " << kps.size();
        for (int r = 0; r < 3; r++) for (int c = 0; c < 4; c++) fr << " " << M(r, c);
        fr << "\n";
        for (size_t k = 0; k < kps.size(); k++) {
            ORB_SLAM3::MapPoint* mp = k < mps.size() ? mps[k] : nullptr;
            bool ok = mp && !mp->isBad();
            fr << "K " << kps[k].pt.x << " " << kps[k].pt.y << " " << kps[k].octave << " " << (ok ? 1 : 0);
            if (ok) { Eigen::Vector3f p = mp->GetWorldPos(); fr << " " << p.x() << " " << p.y() << " " << p.z() << " " << mp->mnId << " " << mp->Observations(); allmp[mp->mnId] = p; }
            fr << "\n";
        }
        double T = i < n - 1 ? ts[i + 1] - ts[i] : 0.1; if (tt[i] < T) usleep((T - tt[i]) * 1e6);   // same real-time pacing as stereo_kitti
    }
    SLAM.Shutdown();
    SLAM.SaveTrajectoryKITTI(out + "/CameraTrajectory.txt");
    SLAM.SaveKeyFrameTrajectoryTUM(out + "/KeyFrameTrajectory.txt");
    ofstream mp(out + "/orb_mappoints.txt"); mp << setprecision(7); for (auto& kv : allmp) mp << kv.first << " " << kv.second.x() << " " << kv.second.y() << " " << kv.second.z() << "\n";
    ofstream tf(out + "/orb_times.txt"); tf << setprecision(9); for (double t : tt) tf << t << "\n";
    cout << "dumped " << n << " frames, " << allmp.size() << " distinct map points\n";
    return 0;
}
