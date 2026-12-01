// NOMINMAX disables the min/max macros from <windows.h> (pulled in via
// System.h on Windows) so std::max / std::min work correctly.
// _USE_MATH_DEFINES must come BEFORE <cmath> so MSVC defines M_PI.
#define NOMINMAX
#define _USE_MATH_DEFINES

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <map>
#include <csignal>
#include <atomic>
#include <cstdlib>                  // system()
#include <sstream>
#include <chrono>
#include <cstdio>
#include <set>
#include <future>
#include <opencv2/photo.hpp>            // cv::inpaint
#include <memory>
#ifdef _WIN32
#include <windows.h>                // MoveFileExA (atomic file replace)
#endif

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>          // needs OpenCV built WITH the dnn module

#include "System.h"
#include "MapPoint.h"
#include "KeyFrame.h"
#include "Map.h"

using namespace std;

// Set when the user presses Ctrl+C, so we can still SAVE before exiting
// (instead of the program being hard-killed with no output files).
static std::atomic<bool> g_stopRequested(false);
static void OnInterrupt(int) { g_stopRequested = true; }

// ORB-SLAM3 Tracking::eTrackingState: 2 = OK (3 = RECENTLY_LOST, 4 = LOST).
// Only OK means a REAL pose: in RECENTLY_LOST the returned Tcw is just a guess.
static const int SLAM_STATE_OK = 2;

static double WallTimeSec()
{
    return std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// ---- YOLO in the BACKGROUND ----
// YOLO on the CPU takes ~250 ms. Before, it ran inside the SLAM loop, so every few
// frames SLAM waited for it ("SLOW FRAME") and lost tracking more easily.
// Now YOLO runs on its own thread: SLAM never waits. Same model, same thresholds,
// same boxes; the results just arrive a few frames later.
struct YoloResult
{
    vector<int> classIds;
    vector<float> confidences;
    vector<cv::Rect> boxes;
    vector<int> selectedIndices;
};

static YoloResult RunYolo(cv::dnn::Net *net, cv::Mat yoloFrame, int inputSize,
                          float confThr, float nmsThr, int nClassNames)
{
    YoloResult r;
    int frameWidth = yoloFrame.cols, frameHeight = yoloFrame.rows;
    cv::Mat blob;
    cv::dnn::blobFromImage(yoloFrame, blob, 1.0/255.0,
                           cv::Size(inputSize, inputSize),
                           cv::Scalar(), true, false);
    net->setInput(blob);
    cv::Mat rawOutput = net->forward();   // YOLOv8: shape [1, 84, 8400]

    cv::Mat output;
    int d1 = rawOutput.size[1];
    int d2 = rawOutput.size[2];
    if(d1 < d2) cv::transpose(rawOutput.reshape(1, d1), output);   // [1,84,8400] -> [8400,84]
    else        output = rawOutput.reshape(1, d1);

    float x_factor = frameWidth  / static_cast<float>(inputSize);
    float y_factor = frameHeight / static_cast<float>(inputSize);
    int numClasses = output.cols - 4;         // 80 for COCO

    for(int i = 0; i < output.rows; i++)
    {
        float* data = output.ptr<float>(i);
        cv::Mat classScores(1, numClasses, CV_32FC1, data + 4);
        cv::Point classIdPoint;
        double maxScore;
        cv::minMaxLoc(classScores, nullptr, &maxScore, nullptr, &classIdPoint);
        if(maxScore < confThr) continue;

        float cxv = data[0], cyv = data[1], wv = data[2], hv = data[3];
        int left   = static_cast<int>((cxv - 0.5f * wv) * x_factor);
        int top    = static_cast<int>((cyv - 0.5f * hv) * y_factor);
        int width  = static_cast<int>(wv * x_factor);
        int height = static_cast<int>(hv * y_factor);

        cv::Rect detectionBox(left, top, width, height);
        detectionBox &= cv::Rect(0, 0, frameWidth, frameHeight);
        if(detectionBox.width <= 0 || detectionBox.height <= 0) continue;
        if(classIdPoint.x < 0 || classIdPoint.x >= nClassNames) continue;

        r.boxes.push_back(detectionBox);
        r.confidences.push_back(static_cast<float>(maxScore));
        r.classIds.push_back(classIdPoint.x);
    }
    cv::dnn::NMSBoxes(r.boxes, r.confidences, confThr, nmsThr, r.selectedIndices);
    return r;
}

// Write a whole file ATOMICALLY: write "<path>.tmp" then rename over <path>.
// A reader (the Python brain) therefore sees either the old or the new file,
// never a half-written one. If Python happens to have the file open at that
// instant Windows refuses the rename; we just skip and try again next time.
static bool AtomicWrite(const string &path, const string &content)
{
    const string tmp = path + ".tmp";
    {
        ofstream f(tmp, ios::binary | ios::trunc);
        if(!f.is_open()) return false;
        f << content;
        if(!f.good()) return false;
    }
#ifdef _WIN32
    return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return std::rename(tmp.c_str(), path.c_str()) == 0;
#endif
}

// ============================================================
// MAP SNAPSHOT for the Python room mapper / opening detector.
// Besides each point's position it stores WHICH KEYFRAMES OBSERVED IT. A ray
// from such a keyframe to the point proves that space is EMPTY — that is how
// an OPEN doorway (rays pass through it) is told apart from a plain wall.
//   # MAPSNAP 1
//   M,seq,unix_time,map_id,n_kf,n_pts
//   K,kf_id,cx,cy,cz,r00..r22          (camera centre + Rwc, row-major)
//   P,pt_id,x,y,z,n_obs,kfA;kfB;...    (up to MAX_OBS observing keyframes)
// It is done in TWO parts so the tracking loop never stalls (a stall while the
// drone is turning = lost tracking):
//   GatherMapSnapshot : copies plain numbers out of SLAM  (fast, tracking thread)
//   WriteMapSnapshot  : formats + writes the file          (slow, background thread)
// ============================================================
struct SnapKF { unsigned long id; float c[3]; float r[9]; };
struct SnapPt { unsigned long id; float x[3]; int n; unsigned long obs[8]; };
struct SnapData { int seq = 0; long mapId = -1; vector<SnapKF> kfs; vector<SnapPt> pts; };

static bool GatherMapSnapshot(const vector<ORB_SLAM3::MapPoint*> &mps, int seq, SnapData &d)
{
    const int MAX_OBS = 8;
    d.seq = seq; d.mapId = -1; d.kfs.clear(); d.pts.clear();
    d.pts.reserve(mps.size());
    std::set<ORB_SLAM3::KeyFrame*> kfs;
    for(ORB_SLAM3::MapPoint* mp : mps)
    {
        if(mp == nullptr || mp->isBad()) continue;
        if(d.mapId < 0 && mp->GetMap() != nullptr) d.mapId = (long)mp->GetMap()->GetId();
        std::map<ORB_SLAM3::KeyFrame*, std::tuple<int,int>> obs = mp->GetObservations();
        SnapPt p; p.id = mp->mnId; p.n = 0;
        for(auto &o : obs)
        {
            ORB_SLAM3::KeyFrame* kf = o.first;
            if(kf == nullptr || kf->isBad()) continue;
            p.obs[p.n++] = kf->mnId;
            kfs.insert(kf);
            if(p.n >= MAX_OBS) break;
        }
        if(p.n < 2) continue;                  // needs 2+ views to give a reliable ray
        Eigen::Vector3f X = mp->GetWorldPos();
        p.x[0] = X[0]; p.x[1] = X[1]; p.x[2] = X[2];
        d.pts.push_back(p);
    }
    for(ORB_SLAM3::KeyFrame* kf : kfs)
    {
        SnapKF k; k.id = kf->mnId;
        Eigen::Vector3f C = kf->GetCameraCenter();
        Eigen::Matrix3f R = kf->GetPoseInverse().rotationMatrix();   // Rwc
        for(int i = 0; i < 3; i++) k.c[i] = C[i];
        for(int r = 0; r < 3; r++) for(int c = 0; c < 3; c++) k.r[r*3 + c] = R(r, c);
        d.kfs.push_back(k);
    }
    return !d.pts.empty() && !d.kfs.empty();
}

// Returns the map id written (or -1 on failure). Touches NO SLAM objects -> thread-safe.
static long WriteMapSnapshot(const SnapData &d, const string &path)
{
    std::ostringstream out;
    out.setf(ios::fixed); out.precision(5);
    out << "# MAPSNAP 1\n";
    out << "M," << d.seq << "," << WallTimeSec() << "," << d.mapId << ","
        << d.kfs.size() << "," << d.pts.size() << "\n";
    for(const SnapKF &k : d.kfs)
    {
        out << "K," << k.id << "," << k.c[0] << "," << k.c[1] << "," << k.c[2];
        for(int i = 0; i < 9; i++) out << "," << k.r[i];
        out << "\n";
    }
    for(const SnapPt &p : d.pts)
    {
        out << "P," << p.id << "," << p.x[0] << "," << p.x[1] << "," << p.x[2] << "," << p.n << ",";
        for(int i = 0; i < p.n; i++) { if(i) out << ";"; out << p.obs[i]; }
        out << "\n";
    }
    return AtomicWrite(path, out.str()) ? d.mapId : -1;
}

// ============================================================
// PHONE-UI OVERLAY (made once with make_ui_mask.py, from ~8 hand-held snapshots)
//   video_roi.txt : x y w h of the REAL video inside the OBS frame. Everything
//                   outside (black side bars, phone edge) is cut away first.
//   ui_mask.png   : the overlay STROKES inside that crop (joystick lines, labels,
//                   icons, HUD text, outlines), only a few pixels wide.
// Those thin strokes are INPAINTED (filled from the room around them) before SLAM
// and YOLO see the picture. That removes the static corners that made SLAM think
// the camera wasn't moving, while keeping ~87% of the video (the room inside the
// translucent joystick circles stays visible). No learning flight needed.
// ============================================================
static const char* UI_MASK_FILE = "ui_mask.png";
static const char* VIDEO_ROI_FILE = "video_roi.txt";

// Fill the overlay strokes from the room around them. Done at HALF resolution
// (4x faster: ~15 ms instead of ~60 ms per frame, same quality for thin strokes):
// the slow loop (~4.5 fps) made tracking fragile; every millisecond counts.
static void FillOverlay(const cv::Mat &src, const cv::Mat &mask, const cv::Mat &maskHalf, cv::Mat &dst)
{
    cv::Mat small, filled, up;
    cv::resize(src, small, maskHalf.size(), 0, 0, cv::INTER_AREA);
    cv::inpaint(small, maskHalf, filled, 2, cv::INPAINT_TELEA);
    cv::resize(filled, up, src.size(), 0, 0, cv::INTER_LINEAR);
    dst = src.clone();
    up.copyTo(dst, mask);
}

// video_roi.txt: "x y w h [fullW fullH]". fullW/fullH = size of the WHOLE OBS
// picture the crop was measured in (default 1280x720 for older files).
static bool LoadVideoRoi(cv::Rect &roi, cv::Size &fullSize)
{
    ifstream f(VIDEO_ROI_FILE);
    int x, y, w, h;
    if(!(f >> x >> y >> w >> h) || w <= 0 || h <= 0) return false;
    roi = cv::Rect(x, y, w, h);
    int fw = 0, fh = 0;
    if(f >> fw >> fh && fw > 0 && fh > 0) fullSize = cv::Size(fw, fh);
    else fullSize = cv::Size(1280, 720);
    return true;
}

// ============================================================
// Save ORB-SLAM3 map points to a PLY file
// ============================================================
void SaveMapPointsToPLY(ORB_SLAM3::System &SLAM, const string &filename)
{
    vector<ORB_SLAM3::MapPoint*> mapPoints = SLAM.GetAllMapPoints();

    size_t validPointsCount = 0;
    for(ORB_SLAM3::MapPoint* mapPoint : mapPoints)
        if(mapPoint != nullptr && !mapPoint->isBad())
            validPointsCount++;

    ofstream file(filename);
    if(!file.is_open())
    {
        cerr << "Cannot create PLY file: " << filename << endl;
        return;
    }

    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "element vertex " << validPointsCount << "\n";
    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";
    file << "end_header\n";

    for(ORB_SLAM3::MapPoint* mapPoint : mapPoints)
    {
        if(mapPoint == nullptr || mapPoint->isBad())
            continue;
        Eigen::Vector3f position = mapPoint->GetWorldPos();
        file << position[0] << " " << position[1] << " " << position[2] << "\n";
    }

    file.close();
    cout << "Saved realtime map points to: " << filename << endl;
    cout << "Number of valid map points: " << validPointsCount << endl;
}


// ============================================================
// Main
// ============================================================
int main(int argc, char **argv)
{
    if(argc != 3 && argc != 4)
    {
        cerr << "Usage: mono_realtime_localization.exe vocabulary settings [cameraIndex]" << endl;
        return 1;
    }

    string vocabPath = argv[1];
    string settingsPath = argv[2];
    // Optional 3rd argument = camera index (OBS Virtual Camera). Defaults to 0.
    int cameraIndex = (argc == 4) ? atoi(argv[3]) : 0;

    // Catch Ctrl+C so the map/trajectory still get saved on exit.
    signal(SIGINT, OnInterrupt);

    // Start ORB-SLAM3 (false = no Pangolin viewer — it crashes on Windows VS builds).
    // We build our OWN split-screen (camera + green features | top-down map) with
    // OpenCV below, which is reliable on Windows. Same look as the reference video.
    ORB_SLAM3::System SLAM(vocabPath, settingsPath,
                           ORB_SLAM3::System::MONOCULAR, false);

    // Phone-UI overlay: video crop + thin stroke mask (see make_ui_mask.py)
    cv::Rect videoRoi;
    cv::Size obsFullSize(1280, 720);
    bool useRoi = LoadVideoRoi(videoRoi, obsFullSize);
    cv::Mat uiMask = cv::imread(UI_MASK_FILE, cv::IMREAD_GRAYSCALE);
    cv::Mat uiMaskHalf;                 // built on the first frame (needs the video size)
    if(useRoi)
        cout << "Video crop from " << VIDEO_ROI_FILE << ": x=" << videoRoi.x << " y=" << videoRoi.y
             << " " << videoRoi.width << "x" << videoRoi.height
             << "  (use neo_cropped.yaml with it!)" << endl;
    if(uiMask.empty())
        cout << "\n*** NO " << UI_MASK_FILE << ": the DJI Fly overlay will corrupt SLAM. "
             << "Run make_ui_mask.py first. ***\n" << endl;
    else
        cout << "Loaded " << UI_MASK_FILE << ": " << (int)(100.0 * cv::countNonZero(uiMask) / uiMask.total())
             << "% of the video is overlay strokes (inpainted)" << endl;

    // Trajectory CSV
    ofstream trajectoryFile("realtime_trajectory.csv");
    if(!trajectoryFile.is_open())
    {
        cerr << "Cannot create realtime_trajectory.csv" << endl;
        return 1;
    }
    trajectoryFile << "frame,x,y,z,yaw,pitch,roll,heading,state,map_id\n";   // old columns unchanged, 3 appended

    // ---- Load YOLOv8 (ONNX, needs OpenCV dnn) ----
    // Absolute paths so the files are found regardless of the working directory.
    // Export the model once with:  yolo export model=yolov8n.pt format=onnx opset=12
    string yoloOnnxPath  = "C:/Users/User/ORB_SLAM3/models/yolo/yolov8n.onnx";
    string yoloNamesPath = "C:/Users/User/ORB_SLAM3/models/yolo/coco.names";

    cv::dnn::Net yoloNet;
    try {
        yoloNet = cv::dnn::readNetFromONNX(yoloOnnxPath);
    } catch(const cv::Exception &exception) {
        cerr << "Failed to load YOLOv8 ONNX: " << exception.what() << endl;
        return 1;
    }
    if(yoloNet.empty()) { cerr << "YOLO network is empty." << endl; return 1; }
    yoloNet.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    yoloNet.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    cout << "YOLOv8 loaded successfully." << endl;

    // ---- COCO class names (same 80 classes as before) ----
    vector<string> classNames;
    ifstream classFile(yoloNamesPath);
    if(!classFile.is_open()) { cerr << "Cannot open: " << yoloNamesPath << endl; return 1; }
    string classLine;
    while(getline(classFile, classLine))
        if(!classLine.empty()) classNames.push_back(classLine);
    classFile.close();
    cout << "Loaded " << classNames.size() << " YOLO classes." << endl;

    // YOLOv8 input size (square). The model was exported at 640x640.
    const int yoloInputSize = 640;

    // ---- Detected objects CSV ----
    ofstream objectsFile("DetectedObjects_SLAM.csv");
    if(!objectsFile.is_open()) { cerr << "Cannot create DetectedObjects_SLAM.csv" << endl; return 1; }
    objectsFile << "frame,object,confidence,x,y,w,h,"
                << "camera_x,camera_y,camera_z,yaw,pitch,roll,"
                << "object_x,object_y,object_z,map_points_count\n";

    // ---- Test 3: obstacle-avoidance response time (capture -> obstacle decision) ----
    // One row per frame: how long (ms) between the picture being on the PC and the
    // obstacle decision being written to nav_status.txt. Average over a flight = the
    // Test 3 result (target <= 200 ms). The drone->PC video delay is NOT included.
    ofstream respFile("obstacle_response.csv");
    respFile << "frame,response_ms,obstacle\n";

    // ---- Camera intrinsics (from YAML; Camera.fx, fallback Camera1.fx) ----
    cv::FileStorage settingsFile(settingsPath, cv::FileStorage::READ);
    if(!settingsFile.isOpened()) { cerr << "Cannot open settings file: " << settingsPath << endl; return 1; }
    float fx = settingsFile["Camera.fx"];
    float fy = settingsFile["Camera.fy"];
    float cx = settingsFile["Camera.cx"];
    float cy = settingsFile["Camera.cy"];
    if(fx == 0.0f || fy == 0.0f) {
        fx = settingsFile["Camera1.fx"]; fy = settingsFile["Camera1.fy"];
        cx = settingsFile["Camera1.cx"]; cy = settingsFile["Camera1.cy"];
    }
    // Resolution the camera must deliver (must match the YAML, or SLAM is wrong).
    int reqWidth  = (int)settingsFile["Camera.width"];
    int reqHeight = (int)settingsFile["Camera.height"];
    if(useRoi)
    {
        // The yaml holds the CROPPED size (what SLAM sees). The camera must deliver
        // the WHOLE OBS picture, which is then cropped. (Bug in the first cropped
        // run: OBS was asked for 1018x714, squeezed the whole screen into it, the
        // crop no longer fitted and the mask landed in the wrong places.)
        reqWidth  = obsFullSize.width;
        reqHeight = obsFullSize.height;
    }
    settingsFile.release();
    if(fx == 0.0f || fy == 0.0f) { cerr << "Camera intrinsics not found." << endl; return 1; }
    cout << "Camera intrinsics: fx=" << fx << " fy=" << fy
         << " cx=" << cx << " cy=" << cy << endl;

    // ========================================================
    // Camera - DJI Neo video via OBS Virtual Camera (Windows)
    // Windows uses cv::CAP_DSHOW (DirectShow), NOT CAP_V4L2.
    // Try cameraIndex = 0, 1, 2 until you get the OBS camera.
    // ========================================================
    cv::VideoCapture camera(cameraIndex, cv::CAP_DSHOW);
    if(!camera.isOpened())
    {
        cerr << "Cannot open camera index " << cameraIndex
             << " (OBS Virtual Camera). Try 1 or 2." << endl;
        return 1;
    }
    // REQUEST the YAML resolution from the camera. Without this, DirectShow
    // defaults to 640x480 even when OBS is outputting 1280x720.
    if(reqWidth > 0 && reqHeight > 0)
    {
        camera.set(cv::CAP_PROP_FRAME_WIDTH,  reqWidth);
        camera.set(cv::CAP_PROP_FRAME_HEIGHT, reqHeight);
    }
    cout << "Camera opened successfully (index " << cameraIndex << ")."
         << " Requested " << reqWidth << "x" << reqHeight << endl;

    // YOLOv8 detects a lot; raise the threshold to cut weak false positives.
    const float confidenceThreshold = 0.50f;
    const float nmsThreshold        = 0.45f;

    const int objectSaveCooldownFrames = 20;
    map<string, int> lastSavedFramePerClass;
    map<string, int> classDetectionCounts;

    // YOLO only every YOLO_EVERY frames: on a CPU it costs far more than tracking,
    // and a slow tracking loop is the #1 cause of losing SLAM while yawing.
    // Between runs the last boxes are kept for display.
    // (YOLO_EVERY is no longer used: YOLO now runs in the background and starts
    //  again as soon as the previous run is finished.)
    const int YOLO_EVERY = 4; (void)YOLO_EVERY;
    vector<int> classIds;
    vector<float> confidences;
    vector<cv::Rect> boxes;
    vector<int> selectedIndices;

    // Background YOLO job + the pose of the frame it was started on
    std::future<YoloResult> yoloJob;
    Sophus::SE3f yoloTcw;  Eigen::Vector3f yoloCamPos(0.0f, 0.0f, 0.0f);
    float yoloYaw = 0.0f, yoloPitch = 0.0f, yoloRoll = 0.0f;
    bool yoloTrackValid = false;  int yoloFrameId = 0;
    // Pose of the frame whose YOLO result is shown now (used to place the objects)
    Sophus::SE3f resTcw;   Eigen::Vector3f resCamPos(0.0f, 0.0f, 0.0f);
    float resYaw = 0.0f, resPitch = 0.0f, resRoll = 0.0f;
    bool resTrackValid = false;   int resFrameId = 0;

    // Map snapshot for the Python opening detector (every SNAPSHOT_EVERY_S, on 'm', on exit)
    const double SNAPSHOT_EVERY_S = 3.0;
    std::future<long> snapJob;  // background writer (only one at a time)
    double prevFrameT = 0.0;
    double lastSnapshotT = 0.0;
    int snapshotSeq = 0;
    long currentMapId = -1;     // ORB-SLAM3 starts a NEW map (new origin + scale) after a hard loss
    int  navSeq = 0;

    // ---- DOOR FRAME for door_watch.py (YOLOE "open doorway" finder, runs in Python) ----
    // Every DOOR_FRAME_EVERY_S the CURRENT picture (cropped, joystick/HUD strokes painted out -
    // the same picture YOLO gets) is saved as door_frame_0.jpg / door_frame_1.jpg (two slots,
    // used in turn, so Python never reads a picture that is being written), and then
    // door_frame.txt says which slot is the newest + the drone's pose at that moment:
    //   seq,unix_time,frame_id,tracking,state,map_id,x,y,z,heading,fwd_x,fwd_y,fwd_z,file,w,h,fx,cx
    // JPEG encoding + writing happen in the BACKGROUND: SLAM never waits for it.
    const double DOOR_FRAME_EVERY_S = 0.5;
    double lastDoorFrameT = 0.0;
    int doorSeq = 0;
    std::future<bool> doorJob;

    cv::Mat frame;
    int frameId = 0;
    bool printedSize = false;

    while(true)
    {
        camera >> frame;
        if(frame.empty()) { cerr << "Empty frame." << endl; continue; }
        double frameCapWall = WallTimeSec();   // Test 3: the picture is on the PC
        if(!printedSize) {
            cout << "Frame size: " << frame.cols << " x " << frame.rows << endl;
        }
        // Cut away everything that is not real video (black bars, phone edge).
        if(useRoi)
        {
            if((videoRoi & cv::Rect(0, 0, frame.cols, frame.rows)) == videoRoi)
                frame = frame(videoRoi).clone();
            else
            {
                cerr << "*** video_roi.txt does not fit the " << frame.cols << "x" << frame.rows
                     << " frame (OBS changed?). Crop AND mask DISABLED - re-run make_ui_mask.py ***" << endl;
                useRoi = false;
                uiMask.release();          // the mask belongs to the crop: never apply it elsewhere
            }
        }
        if(!uiMask.empty() && uiMask.size() != frame.size())
        {
            cerr << "*** ui_mask.png is " << uiMask.cols << "x" << uiMask.rows << " but the video is "
                 << frame.cols << "x" << frame.rows << ". Mask DISABLED - re-run make_ui_mask.py ***" << endl;
            uiMask.release();
        }
        if(!uiMask.empty() && uiMaskHalf.empty())
        {
            cv::resize(uiMask, uiMaskHalf, cv::Size(frame.cols / 2, frame.rows / 2), 0, 0, cv::INTER_NEAREST);
            cv::dilate(uiMaskHalf, uiMaskHalf, cv::Mat());          // 3x3: no stroke slips through
        }
        if(!printedSize) {
            cout << "Video used by SLAM/YOLO: " << frame.cols << " x " << frame.rows << endl;
            printedSize = true;
        }

        double frameTime = static_cast<double>(cv::getTickCount()) / cv::getTickFrequency();
        // A long gap between frames (> 150 ms) while the drone moves is a classic
        // cause of lost tracking. Print it so a loss can be matched to a stall.
        if(prevFrameT > 0.0 && frameTime - prevFrameT > 0.15)
            cout << "SLOW FRAME: " << (int)((frameTime - prevFrameT) * 1000) << " ms since last frame" << endl;
        prevFrameT = frameTime;

        // ---- Image enhancement for SLAM (more & stronger features -> fewer
        // tracking losses in uneven light / low texture). We feed SLAM a
        // contrast-boosted GRAYSCALE image (CLAHE); YOLO + the display keep the
        // original COLOR frame. Set ENHANCE_FOR_SLAM=false to disable. ----
        const bool ENHANCE_FOR_SLAM = true;
        cv::Mat slamInput;
        if(ENHANCE_FOR_SLAM)
        {
            cv::Mat gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            if(!uiMask.empty())                // fill the overlay strokes from the room around them
            {
                cv::Mat filled;
                FillOverlay(gray, uiMask, uiMaskHalf, filled);
                gray = filled;
            }
            static cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
            clahe->apply(gray, slamInput);     // 1-channel; ORB-SLAM3 accepts grayscale
        }
        else
        {
            if(!uiMask.empty())
                FillOverlay(frame, uiMask, uiMaskHalf, slamInput);
            else
                slamInput = frame.clone();
        }

        // ---- ORB-SLAM3 tracking (Sophus API - same as Ubuntu) ----
        Sophus::SE3f Tcw = SLAM.TrackMonocular(slamInput, frameTime);
        int trackingState = SLAM.GetTrackingState();
        bool trackingIsValid = (trackingState == SLAM_STATE_OK) && !Tcw.matrix().isZero(0);

        Eigen::Vector3f cameraPosition(0.0f, 0.0f, 0.0f);
        Eigen::Vector3f cameraForward(0.0f, 0.0f, 1.0f);
        float yaw = 0.0f, pitch = 0.0f, roll = 0.0f;
        float heading = 0.0f;   // TRUE heading: rotation about SLAM's vertical-ish Y axis (deg, + = right)

        if(trackingIsValid)
        {
            Sophus::SE3f Twc = Tcw.inverse();
            cameraPosition = Twc.translation();
            Eigen::Matrix3f Rwc = Twc.rotationMatrix();

            yaw   = atan2(Rwc(1,0), Rwc(0,0));
            pitch = atan2(-Rwc(2,0), sqrt(Rwc(2,1)*Rwc(2,1) + Rwc(2,2)*Rwc(2,2)));
            roll  = atan2(Rwc(2,1), Rwc(2,2));
            yaw   = yaw   * 180.0f / static_cast<float>(M_PI);
            pitch = pitch * 180.0f / static_cast<float>(M_PI);
            roll  = roll  * 180.0f / static_cast<float>(M_PI);
            // NOTE: 'yaw' above is kept only for old CSV readers. ORB-SLAM3's world frame
            // is the FIRST camera frame (X right, Y down, Z forward), so turning over the
            // floor is rotation about Y. The camera's forward axis is Rwc's 3rd column.
            cameraForward = Rwc.col(2);
            heading = atan2(cameraForward[0], cameraForward[2]) * 180.0f / static_cast<float>(M_PI);

            cout << "Frame " << frameId
                 << " | X=" << cameraPosition[0] << " Y=" << cameraPosition[1]
                 << " Z=" << cameraPosition[2]
                 << " | Yaw=" << yaw << " Pitch=" << pitch << " Roll=" << roll << endl;

            trajectoryFile << frameId << "," << cameraPosition[0] << ","
                           << cameraPosition[1] << "," << cameraPosition[2] << ","
                           << yaw << "," << pitch << "," << roll << ","
                           << heading << "," << trackingState << "," << currentMapId << "\n";
        }
        else
        {
            cout << "Frame " << frameId << " | Tracking not ready / LOST (state "
                 << trackingState << ")" << endl;
        }

        // ---- Object detection (YOLO) — still ON, but NAVIGATION ignores it ----
        // YOLO keeps detecting/labelling objects (boxes, the objects PLY, precision
        // report) — that part stays. What changed: the NAVIGATION no longer uses YOLO
        // at all. Obstacles come ONLY from the map points (see section 3), because YOLO
        // was flagging FAR objects (a sofa across the room) as obstacles. So detection
        // and navigation are now separate: YOLO = "what things are", map points = "am I
        // close to something". Set RUN_YOLO = false only if you want to skip YOLO for speed.
        const bool RUN_YOLO = true;

        // yoloRan = true only on the frame where a NEW YOLO result arrives
        // (then it is printed / counted / saved once, exactly like before).
        int frameWidth = frame.cols, frameHeight = frame.rows;   // still used by the navigation below
        bool yoloRan = false;
        if(RUN_YOLO)
        {
            bool idle = !yoloJob.valid();
            if(!idle && yoloJob.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
            {
                YoloResult r = yoloJob.get();          // finished: take the result
                classIds        = r.classIds;
                confidences     = r.confidences;
                boxes           = r.boxes;
                selectedIndices = r.selectedIndices;
                resTcw = yoloTcw;  resCamPos = yoloCamPos;
                resYaw = yoloYaw;  resPitch = yoloPitch;  resRoll = yoloRoll;
                resTrackValid = yoloTrackValid;  resFrameId = yoloFrameId;
                yoloRan = true;
                idle = true;
            }
            if(idle)                                   // start YOLO on THIS frame
            {
                cv::Mat yoloFrame;                     // its OWN copy (the loop keeps drawing on 'frame')
                if(!uiMask.empty())
                    FillOverlay(frame, uiMask, uiMaskHalf, yoloFrame);   // overlay strokes removed
                else
                    yoloFrame = frame.clone();
                if(yoloFrame.data == frame.data) yoloFrame = yoloFrame.clone();
                yoloTcw = Tcw;  yoloCamPos = cameraPosition;
                yoloYaw = yaw;  yoloPitch = pitch;  yoloRoll = roll;
                yoloTrackValid = trackingIsValid;  yoloFrameId = frameId;
                yoloJob = std::async(std::launch::async, RunYolo, &yoloNet, yoloFrame,
                                     yoloInputSize, confidenceThreshold, nmsThreshold,
                                     (int)classNames.size());
            }
        }

        // ---- door frame for door_watch.py (BEFORE anything is drawn on 'frame') ----
        {
            bool doorBusy = doorJob.valid() &&
                            doorJob.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
            if(!doorBusy && frameTime - lastDoorFrameT >= DOOR_FRAME_EVERY_S)
            {
                if(doorJob.valid()) doorJob.get();
                lastDoorFrameT = frameTime;
                cv::Mat doorFrame;                     // its OWN copy, overlay strokes removed
                if(!uiMask.empty())
                    FillOverlay(frame, uiMask, uiMaskHalf, doorFrame);
                else
                    doorFrame = frame.clone();
                if(doorFrame.data == frame.data) doorFrame = doorFrame.clone();
                ++doorSeq;
                const string img = "door_frame_" + to_string(doorSeq % 2) + ".jpg";
                std::ostringstream meta;
                meta << doorSeq << ",";
                meta.setf(ios::fixed); meta.precision(3);
                meta << WallTimeSec() << "," << frameId << "," << (trackingIsValid ? 1 : 0) << ","
                     << trackingState << "," << currentMapId << ",";
                meta.precision(6);
                meta << cameraPosition[0] << "," << cameraPosition[1] << "," << cameraPosition[2] << ","
                     << heading << ","
                     << cameraForward[0] << "," << cameraForward[1] << "," << cameraForward[2] << ","
                     << img << "," << doorFrame.cols << "," << doorFrame.rows << ","
                     << fx << "," << cx << "\n";
                const string metaStr = meta.str();
                doorJob = std::async(std::launch::async, [doorFrame, img, metaStr]() {
                    vector<uchar> buf;
                    if(!cv::imencode(".jpg", doorFrame, buf, {cv::IMWRITE_JPEG_QUALITY, 90})) return false;
                    if(!AtomicWrite(img, string(buf.begin(), buf.end()))) return false;
                    return AtomicWrite("door_frame.txt", metaStr);     // only AFTER the picture is complete
                });
            }
        }

        // Get the map points every tracked frame now (needed for obstacle
        // detection from geometry, not just for object localization).
        vector<ORB_SLAM3::MapPoint*> mapPoints;
        if(trackingIsValid)
            mapPoints = SLAM.GetAllMapPoints();

        bool mapJustChanged = false;
        for(ORB_SLAM3::MapPoint* mp : mapPoints)
        {
            if(mp == nullptr || mp->isBad() || mp->GetMap() == nullptr) continue;
            long id = (long)mp->GetMap()->GetId();
            if(id != currentMapId)
            {
                if(currentMapId >= 0)
                    cout << "*** ORB-SLAM3 switched to a NEW MAP (" << currentMapId << " -> " << id
                         << "): old coordinates are no longer valid ***" << endl;
                currentMapId = id;
                mapJustChanged = true;
            }
            break;
        }

        for(int selectedIndex : selectedIndices)
        {
            if(selectedIndex < 0 || selectedIndex >= (int)boxes.size()) continue;
            cv::Rect box = boxes[selectedIndex];
            int classId = classIds[selectedIndex];
            float confidence = confidences[selectedIndex];
            string label = classNames[classId];

            cv::rectangle(frame, box, cv::Scalar(0,255,0), 2);
            int labelY = std::max(20, box.y - 5);
            cv::putText(frame, label, cv::Point(box.x, labelY),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0,255,0), 2);

            if(!yoloRan) continue;          // stale boxes: draw only, don't log/count again
            cout << "Detected: " << label << " | Confidence: " << confidence << endl;
            classDetectionCounts[label]++;

            // ---- Estimate object position from map points inside the box ----
            Eigen::Vector3f objectSum(0.0f, 0.0f, 0.0f);
            int objectPointCount = 0;

            // use the camera pose of the frame YOLO looked at (not the current one)
            if(trackingIsValid && resTrackValid)
            {
                for(ORB_SLAM3::MapPoint* mapPoint : mapPoints)
                {
                    if(mapPoint == nullptr || mapPoint->isBad()) continue;
                    Eigen::Vector3f worldPoint = mapPoint->GetWorldPos();
                    Eigen::Vector3f cameraPoint = resTcw.rotationMatrix() * worldPoint + resTcw.translation();
                    if(cameraPoint[2] <= 0.0f) continue;
                    float imageX = fx * cameraPoint[0] / cameraPoint[2] + cx;
                    float imageY = fy * cameraPoint[1] / cameraPoint[2] + cy;
                    if(imageX >= box.x && imageX <= box.x + box.width &&
                       imageY >= box.y && imageY <= box.y + box.height)
                    {
                        objectSum += worldPoint;
                        objectPointCount++;
                    }
                }
            }

            float objectX = 0.0f, objectY = 0.0f, objectZ = 0.0f;
            if(objectPointCount > 0)
            {
                Eigen::Vector3f objectPosition = objectSum / static_cast<float>(objectPointCount);
                objectX = objectPosition[0]; objectY = objectPosition[1]; objectZ = objectPosition[2];
            }

            if(objectPointCount > 0)
            {
                bool recentlySaved = false;
                map<string,int>::iterator found = lastSavedFramePerClass.find(label);
                if(found != lastSavedFramePerClass.end() &&
                   (resFrameId - found->second) < objectSaveCooldownFrames)
                    recentlySaved = true;

                if(!recentlySaved)
                {
                    objectsFile << resFrameId << "," << label << "," << confidence << ","
                                << box.x << "," << box.y << "," << box.width << "," << box.height << ","
                                << resCamPos[0] << "," << resCamPos[1] << "," << resCamPos[2] << ","
                                << resYaw << "," << resPitch << "," << resRoll << ","
                                << objectX << "," << objectY << "," << objectZ << ","
                                << objectPointCount << "\n";
                    lastSavedFramePerClass[label] = resFrameId;
                }
            }
        }

        // ============================================================
        // 2b: NAVIGATION STATUS — write a tiny file the Python brain reads.
        // OBSTACLES COME FROM THE MAP POINTS (geometry), so it also sees WALLS
        // and anything solid — not just YOLO objects. YOLO is only used to add
        // a label (what the thing is). Split the view into LEFT|CENTER|RIGHT.
        //
        // Monocular SLAM has no absolute scale, so "close" is RELATIVE: we call
        // a point "near" if it is much closer than the typical scene depth
        // (the median). Many near points in the CENTER third = obstacle ahead;
        // turn toward whichever side has fewer near points.
        // ============================================================
        {
            const float W = static_cast<float>(frameWidth);
            const float H = static_cast<float>(frameHeight);

            // ---- tuning knobs — THE ONE TO ADJUST IS NEAR_MIN_C ----
            //   NEAR_MIN_C : how CLOSE it must be before turning.
            //     HIGHER  = only avoids things it's REALLY close to (more forward flying).
            //     LOWER   = avoids sooner (turns more, flies less).
            //     Close objects gave nearC ~ 60-140 in your runs; far ones ~ 4-16, so 25
            //     ignores far stuff and reacts only when genuinely close. Raise to ~40 if
            //     it still turns too early; lower to ~15 if it gets too close before turning.
            const int   NEAR_MIN_C    = 35;    // this many CLOSE points in the center -> obstacle
            const float NEAREST_RATIO = 0.40f; // one point < 40% of scene median (+ near pts) -> very close protrusion

            // --- 1) project map points, bucket into LEFT/CENTER/RIGHT depths ---
            vector<float> dL, dC, dR, dAll;
            dAll.reserve(mapPoints.size());

            if(trackingIsValid)
            {
                for(ORB_SLAM3::MapPoint* mp : mapPoints)
                {
                    if(mp == nullptr || mp->isBad()) continue;
                    Eigen::Vector3f wp = mp->GetWorldPos();
                    Eigen::Vector3f cp = Tcw.rotationMatrix() * wp + Tcw.translation();
                    float z = cp[2];
                    if(z <= 0.0f) continue;                       // behind the camera
                    float ix = fx * cp[0] / z + cx;
                    float iy = fy * cp[1] / z + cy;
                    if(ix < 0 || ix >= W || iy < 0 || iy >= H) continue;   // outside view
                    dAll.push_back(z);
                    if(ix < W/3.0f)            dL.push_back(z);
                    else if(ix < 2.0f*W/3.0f)  dC.push_back(z);
                    else                       dR.push_back(z);
                }
            }

            auto medianOf = [](vector<float>& v) -> float {
                if(v.empty()) return -1.0f;
                sort(v.begin(), v.end());
                return v[v.size()/2];
            };
            float mAll = medianOf(dAll);
            float mL   = medianOf(dL);
            float mC   = medianOf(dC);   // (medianOf sorts dC, so dC.front() below is the nearest)
            float mR   = medianOf(dR);
            float nearestC = dC.empty() ? -1.0f : dC.front();  // closest center point

            // "near" counts kept only so the brain/screen can show something human.
            // A point is near if it's closer than 0.7x the whole-scene median.
            int nearLeft = 0, nearCenter = 0, nearRight = 0;
            if(mAll > 0.0f)
            {
                float t = 0.70f * mAll;
                for(float z : dL) if(z < t) nearLeft++;
                for(float z : dC) if(z < t) nearCenter++;
                for(float z : dR) if(z < t) nearRight++;
            }

            // --- 2) YOLO: find the biggest object in the CENTER. Its box size is
            // our most reliable "how close am I?" signal for a head-on obstacle:
            // as you approach, the box GROWS. (Monocular geometry is weak straight
            // ahead because moving forward gives almost no parallax there.)
            const float frameArea = W * H;
            float biggestCentralFrac = 0.0f;    // fraction of the frame the object fills
            float biggestCentralCx   = W * 0.5f;// where it sits (for turn direction)
            string obstacleLabel = "none";
            for(int si : selectedIndices)
            {
                if(si < 0 || si >= (int)boxes.size()) continue;
                cv::Rect b = boxes[si];
                float frac = (b.width * b.height) / frameArea;
                float bcx  = b.x + b.width * 0.5f;
                if(bcx >= W/3.0f && bcx < 2.0f*W/3.0f && frac > biggestCentralFrac)
                {
                    biggestCentralFrac = frac;
                    biggestCentralCx   = bcx;
                    obstacleLabel = classNames[classIds[si]];
                }
            }

            // --- 3) decide: obstacle ahead?  MAP POINTS ONLY (no YOLO) ---
            // You found the real problem: YOLO flagged FAR objects (the sofa across the
            // room) as obstacles, so the drone never went forward. Now obstacles come
            // ONLY from the map points, and ONLY when something is GENUINELY CLOSE right
            // in front — a BIG cluster of near points in the center. Far things (few
            // near points) are ignored, so it keeps flying forward until it is actually
            // close to something, then turns away. This is exactly what you asked for.

            // (a) a BIG cluster of near points in the center = you are CLOSE to a solid
            //     object ahead. In your runs, being close gave nearC ~ 60-140, while far
            //     objects gave ~ 4-16 — so a high threshold reacts only when truly close.
            bool manyNearCenter = (nearCenter >= NEAR_MIN_C);

            // (b) one VERY close point dead ahead (a thin protrusion), backed by a few
            //     near points so a single noisy point can't fire it.
            bool nearestClose = false;
            if(nearestC > 0.0f && mAll > 0.0f)
                nearestClose = (nearestC < NEAREST_RATIO * mAll) && (nearCenter >= 5);

            bool rawObstacle = (manyNearCenter || nearestClose);   // <-- map points only

            // ---- COMMIT to a turn direction (anti-oscillation) ----
            // Real reactive robots don't flip left/right every frame. When an obstacle
            // FIRST appears we choose ONE direction (toward the more-open side, or away
            // from a YOLO object) and KEEP turning that way until the path has been
            // clear for a few frames. This kills the left/right/left jitter, and the
            // "clear for N frames" release also gives us the safety hysteresis (a single
            // sparse/blurry frame can't blink the alarm off).
            static string committedDir = "none";
            static int    clearRun     = 0;
            const  int    CLEAR_FRAMES = 8;    // consecutive clear frames needed to release a turn

            if(rawObstacle)
            {
                if(committedDir == "none")
                {
                    if(mL > 0.0f && mR > 0.0f)
                        committedDir = (mL >= mR) ? "left" : "right";                 // more-open side
                    else
                        committedDir = (biggestCentralCx > W * 0.5f) ? "left" : "right"; // away from object
                }
                clearRun = 0;
            }
            else if(committedDir != "none")
            {
                if(++clearRun >= CLEAR_FRAMES) { committedDir = "none"; clearRun = 0; }
            }

            int    obstacleAhead = (committedDir != "none") ? 1 : 0;
            string turn          = (committedDir != "none") ? committedDir : "none";

            // source label (for the on-screen text + debugging). Obstacles are map-only now.
            string obstacleSrc = "none";
            if(obstacleAhead)
                obstacleSrc = rawObstacle ? "MAP" : "HOLD";   // HOLD = coasting after clear, still turning

            // nav_status.txt, one CSV line, replaced ATOMICALLY every frame:
            //  0 tracking  1-3 x,y,z  4 heading(deg, about SLAM Y; was a wrong 'yaw')
            //  5 obstacle  6 turn  7 label  8 nearL  9 nearC  10 nearR  11 boxFrac  12 src
            //  13 trackingState  14 mapId  15 seq (increments every write)  16 unix time
            //  17-19 camera forward vector in SLAM world
            // Fields 0-12 keep their old positions, so autopilot_circle.py still works.
            {
                std::ostringstream nav;
                nav << (trackingIsValid ? 1 : 0) << ","
                    << cameraPosition[0] << "," << cameraPosition[1] << "," << cameraPosition[2] << ","
                    << heading << ","
                    << obstacleAhead << "," << turn << "," << obstacleLabel << ","
                    << nearLeft << "," << nearCenter << "," << nearRight << ","
                    << biggestCentralFrac << "," << obstacleSrc << ","
                    << trackingState << "," << currentMapId << "," << ++navSeq << ",";
                nav.setf(ios::fixed); nav.precision(3);
                nav << WallTimeSec() << ","
                    << cameraForward[0] << "," << cameraForward[1] << "," << cameraForward[2] << "\n";
                AtomicWrite("nav_status.txt", nav.str());
                // ---- Test 3: log capture -> obstacle-decision latency for THIS frame ----
                respFile << frameId << "," << (WallTimeSec() - frameCapWall) * 1000.0 << ","
                         << obstacleAhead << "\n";
            }

            // Draw a big warning on the video window so you SEE it fire in real time.
            if(obstacleAhead)
            {
                char nc[64];
                snprintf(nc, sizeof(nc), "OBSTACLE[%s] -> TURN %s  (nearC=%d)",
                         obstacleSrc.c_str(), turn.c_str(), nearCenter);
                cv::putText(frame, nc, cv::Point(30, 60),
                            cv::FONT_HERSHEY_SIMPLEX, 1.1, cv::Scalar(0, 0, 255), 3);
            }
        }

        // ================= SPLIT-SCREEN DEMO VIEW (like the reference video) =================
        // LEFT  = drone camera with GREEN ORB feature dots.
        // RIGHT = the live top-down MAP building up in real time (points + camera path).
        // This is the "watch the map build" view — recorded live, not opened later.
        static std::vector<cv::Point2f> g_traj;   // camera path in world (X,Z), persists across frames

        // LEFT PANEL = EXACTLY what SLAM sees: the enhanced GRAYSCALE input with the
        // phone UI masked out (black strips), plus the green feature dots. This shows
        // your supervisor the real SLAM view — no joysticks, no phone clutter — like
        // the reference video. Set SHOW_SLAM_VIEW=false to show the raw color camera.
        const bool SHOW_SLAM_VIEW = true;
        cv::Mat leftPanel;
        if(SHOW_SLAM_VIEW && slamInput.channels() == 1)
            cv::cvtColor(slamInput, leftPanel, cv::COLOR_GRAY2BGR);  // gray -> 3ch so we can draw in color
        else
            leftPanel = frame;

        // draw green feature dots (map points currently in view) on the left panel
        if(trackingIsValid)
        {
            for(ORB_SLAM3::MapPoint* mp : mapPoints)
            {
                if(mp == nullptr || mp->isBad()) continue;
                Eigen::Vector3f wp = mp->GetWorldPos();
                Eigen::Vector3f cp = Tcw.rotationMatrix() * wp + Tcw.translation();
                float z = cp[2];
                if(z <= 0.0f) continue;
                float ix = fx * cp[0] / z + cx;
                float iy = fy * cp[1] / z + cy;
                if(ix < 0 || ix >= leftPanel.cols || iy < 0 || iy >= leftPanel.rows) continue;
                cv::circle(leftPanel, cv::Point((int)ix, (int)iy), 2, cv::Scalar(0, 255, 0), -1);
            }
            if(mapJustChanged) g_traj.clear();      // new map = new coordinates
            g_traj.push_back(cv::Point2f(cameraPosition[0], cameraPosition[2]));
        }

        // also draw the YOLO object boxes on the SLAM-view panel (orange), so the
        // recording shows BOTH: the SLAM features (green) AND the detected objects.
        for(int si : selectedIndices)
        {
            if(si < 0 || si >= (int)boxes.size()) continue;
            cv::Rect b = boxes[si] & cv::Rect(0, 0, leftPanel.cols, leftPanel.rows);
            if(b.width <= 0 || b.height <= 0) continue;
            string lbl = classNames[classIds[si]];
            char t[80]; snprintf(t, sizeof(t), "%s %.0f%%", lbl.c_str(), confidences[si] * 100.0f);
            cv::rectangle(leftPanel, b, cv::Scalar(0, 200, 255), 2);          // orange box
            int ly = std::max(18, b.y - 6);
            cv::putText(leftPanel, t, cv::Point(b.x, ly),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 255), 2);
        }

        // ---- NO CROP: show the FULL phone view in the left panel ----
        // We tried trimming the joysticks/UI off the display, but it left too little
        // of the room. Since the mapping + circle flight worked well with the full
        // view, we keep the WHOLE phone feed here (camera + joysticks + UI). This is
        // display-only and never affected the map anyway (SLAM uses the full frame).
        cv::putText(leftPanel, "SLAM VIEW (features + objects)", cv::Point(15, 34),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 2);

        // (2) build the top-down MAP panel (square, same height as the camera frame)
        int mapH = frame.rows, mapW = frame.rows;
        cv::Mat mapPanel(mapH, mapW, CV_8UC3, cv::Scalar(18, 18, 18));
        {
            std::vector<cv::Point2f> pts;
            if(trackingIsValid)
                for(ORB_SLAM3::MapPoint* mp : mapPoints)
                {
                    if(mp == nullptr || mp->isBad()) continue;
                    Eigen::Vector3f wp = mp->GetWorldPos();
                    pts.push_back(cv::Point2f(wp[0], wp[2]));   // world X (right), world Z (forward)
                }
            float minx = 1e9f, maxx = -1e9f, minz = 1e9f, maxz = -1e9f;
            auto inc = [&](float x, float z){ if(x<minx)minx=x; if(x>maxx)maxx=x; if(z<minz)minz=z; if(z>maxz)maxz=z; };
            for(auto& p : pts)    inc(p.x, p.y);
            for(auto& p : g_traj) inc(p.x, p.y);
            if(maxx > minx && maxz > minz)
            {
                float span = std::max(maxx - minx, maxz - minz) * 1.15f + 1e-4f;
                float cxw = (minx + maxx) * 0.5f, czw = (minz + maxz) * 0.5f;
                auto toPx = [&](float x, float z){
                    int px = (int)((x - cxw) / span * mapW + mapW * 0.5f);
                    int py = (int)(mapH * 0.5f - (z - czw) / span * mapH);   // forward = up
                    return cv::Point(px, py);
                };
                for(auto& p : pts)
                    cv::circle(mapPanel, toPx(p.x, p.y), 1, cv::Scalar(210, 210, 210), -1);
                for(size_t i = 1; i < g_traj.size(); ++i)
                    cv::line(mapPanel, toPx(g_traj[i-1].x, g_traj[i-1].y),
                             toPx(g_traj[i].x, g_traj[i].y), cv::Scalar(0, 220, 0), 2);
                if(!g_traj.empty())
                    cv::circle(mapPanel, toPx(g_traj.back().x, g_traj.back().y), 5, cv::Scalar(0, 0, 255), -1);
            }
        }
        cv::putText(mapPanel, "LIVE MAP (top-down)", cv::Point(15, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);
        {
            char cnt[48]; snprintf(cnt, sizeof(cnt), "points: %d", (int)g_traj.size() ? (int)mapPoints.size() : 0);
            cv::putText(mapPanel, cnt, cv::Point(15, mapH - 20),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(180, 180, 180), 2);
        }

        // (3) show both side by side in ONE window (easy to screen-record)
        cv::Mat combined;
        cv::hconcat(leftPanel, mapPanel, combined);
        // The camera(1280) + map(720) = 2000 px is wider than most screens, which
        // pushes the map panel off the right edge. Shrink it hard so BOTH fit (~1200).
        const int TARGET_W = 1200;
        if(combined.cols > TARGET_W)
        {
            double s = (double)TARGET_W / combined.cols;
            cv::resize(combined, combined, cv::Size(), s, s, cv::INTER_AREA);
        }
        static bool winInit = false;
        if(!winInit) {
            // resizable window: drag its edges to fit your screen and see BOTH panels
            cv::namedWindow("MOSQUITO - drone camera + live map", cv::WINDOW_NORMAL);
            cv::resizeWindow("MOSQUITO - drone camera + live map", combined.cols, combined.rows);
            winInit = true;
        }
        // ---- UI-mask status, drawn BIG on the window (the console scrolls too fast) ----
        {
            string msg; cv::Scalar col;
            if(uiMask.empty())
            {
                msg = "NO UI MASK - run make_ui_mask.py";
                col = cv::Scalar(0, 0, 255);                                // red
            }
            else
            {
                msg = "UI overlay removed";
                col = cv::Scalar(0, 200, 0);                                // green
            }
            cv::putText(combined, msg, cv::Point(20, 50), cv::FONT_HERSHEY_SIMPLEX, 1.2,
                        cv::Scalar(0, 0, 0), 6);                            // black outline
            cv::putText(combined, msg, cv::Point(20, 50), cv::FONT_HERSHEY_SIMPLEX, 1.2, col, 2);
        }
        cv::imshow("MOSQUITO - drone camera + live map", combined);
        // ====================================================================================

        // ---- Exit conditions (any of them saves cleanly) ----
        int key = cv::waitKey(1);
        // ---- map snapshot for the opening detector (every 2 s, or press M) ----
        bool snapBusy = snapJob.valid() &&
                        snapJob.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
        if(trackingIsValid && !snapBusy &&
           (frameTime - lastSnapshotT >= SNAPSHOT_EVERY_S || key == 'm' || key == 'M'))
        {
            if(snapJob.valid()) snapJob.get();
            lastSnapshotT = frameTime;
            double g0 = static_cast<double>(cv::getTickCount()) / cv::getTickFrequency();
            std::shared_ptr<SnapData> data = std::make_shared<SnapData>();
            if(GatherMapSnapshot(mapPoints, ++snapshotSeq, *data))      // reuses this frame's points
                snapJob = std::async(std::launch::async,
                                     [data]() { return WriteMapSnapshot(*data, "map_snapshot.txt"); });
            int gms = (int)((static_cast<double>(cv::getTickCount()) / cv::getTickFrequency() - g0) * 1000);
            if(gms > 30 || key == 'm' || key == 'M')
                cout << "Map snapshot #" << snapshotSeq << ": " << data->pts.size() << " pts, "
                     << data->kfs.size() << " KF, copy took " << gms << " ms" << endl;
        }

        if(key == 27 || key == 'q' || key == 'Q') break;          // ESC or Q (window must be focused)
        if(g_stopRequested) break;                                // Ctrl+C in the terminal
        if(cv::getWindowProperty("MOSQUITO - drone camera + live map",
                                 cv::WND_PROP_VISIBLE) < 1) break; // window closed with the X button

        frameId++;
    }

    if(yoloJob.valid()) yoloJob.wait();     // let the background YOLO finish
    if(doorJob.valid()) doorJob.wait();     // and the last door frame
    // ---- Save the map, close the CSV files ----
    SaveMapPointsToPLY(SLAM, "realtime_map_points.ply");
    // Final snapshot (keeps the last map for offline opening detection).
    if(snapJob.valid()) snapJob.wait();
    {
        SnapData last;
        if(GatherMapSnapshot(SLAM.GetAllMapPoints(), ++snapshotSeq, last) &&
           WriteMapSnapshot(last, "map_snapshot_final.txt") >= 0)
            cout << "Saved map_snapshot_final.txt (for opening_detector.py)" << endl;
    }
    trajectoryFile.close();
    objectsFile.close();
    respFile.close();                       // Test 3: obstacle-response log
    camera.release();
    cv::destroyAllWindows();

    // ========================================================
    // Convert the CSV output into the extra PLY clouds by calling
    // the Python script (same clouds you made on Ubuntu):
    //   realtime_trajectory.ply, realtime_camera_axes.ply, realtime_objects.ply
    // system() just runs the command line "python csv_to_ply.py".
    // The script must be in the same folder as the exe, and Python installed.
    // ========================================================
    // The script lives in a PERMANENT folder (the project root), not in the
    // build folder, so deleting build_vs2022 does not delete it. It still reads
    // and writes the CSV/PLY files in the current working directory (Release).
    cout << "Converting CSV -> PLY (running csv_to_ply.py) ..." << endl;
    int pyResult = system("python C:/Users/User/ORB_SLAM3/csv_to_ply.py");
    if(pyResult != 0)
        cout << "Note: csv_to_ply.py did not run (code " << pyResult
             << "). Make sure Python is installed and csv_to_ply.py is at "
             << "C:/Users/User/ORB_SLAM3/csv_to_ply.py" << endl;

    // ---- Precision report ----
    {
        int totalDetections = 0;
        for(map<string,int>::iterator it = classDetectionCounts.begin(); it != classDetectionCounts.end(); ++it)
            totalDetections += it->second;

        cout << "\n===== Object-Detection Precision =====" << endl;
        cout << "Total detections during the run: " << totalDetections << endl;

        int truePositives = 0, falsePositives = 0;
        if(totalDetections > 0)
        {
            cout << "For each class, type y if REAL, n if wrong." << endl;
            for(map<string,int>::iterator it = classDetectionCounts.begin(); it != classDetectionCounts.end(); ++it)
            {
                cout << " - " << it->first << " (" << it->second << " detections) correct? [y/n]: ";
                string answer; cin >> answer;
                if(!answer.empty() && (answer[0]=='y' || answer[0]=='Y')) truePositives += it->second;
                else falsePositives += it->second;
            }
        }
        float precision = 0.0f;
        if(truePositives + falsePositives > 0)
            precision = 100.0f * (float)truePositives / (float)(truePositives + falsePositives);
        cout << "TP=" << truePositives << " FP=" << falsePositives << " Precision=" << precision << " %" << endl;

        ofstream precisionFile("precision_report.txt");
        if(precisionFile.is_open())
        {
            precisionFile << "TP," << truePositives << "\n";
            precisionFile << "FP," << falsePositives << "\n";
            precisionFile << "Precision_percent," << precision << "\n";
            precisionFile.close();
        }
    }

    SLAM.Shutdown();
    cout << "Program finished successfully." << endl;
    return 0;
}
