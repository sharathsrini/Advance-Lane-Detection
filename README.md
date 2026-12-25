<p align="center"><img src="assets/banner.svg" width="100%" alt="Advanced Lane Finding: Curved lanes, road curvature and the car's offset from centre"></p>

> *A learning project from 2018, kept for reference and no longer maintained. Newer work is on [the project map](https://sharathsrini.github.io/map/).*

Straight-line lane detection breaks on curves. This pipeline corrects the camera's lens distortion, isolates lane paint by colour and edge strength, warps the road into a bird's-eye view, fits a curve to each line, and draws the lane back onto the video along with how sharply the road bends and how far the car sits from the centre.

### How it works

```mermaid
flowchart LR
    C["Calibrate camera<br/>chessboard photos"] --> U["Undistort frame"]
    U --> T["Threshold<br/>HLS colour + Sobel gradient"]
    T --> W["Warp to<br/>bird's-eye view"]
    W --> L["Find lines<br/>histogram + sliding windows<br/>fit 2nd-order polynomial"]
    L --> R["Curvature in metres<br/>offset from centre"]
    R --> D(["Draw lane back<br/>on the frame"])
```

### Step by step

<table>
<tr><td width="50%" align="center"><img src="Output_Images/output_5_0.png" width="100%" alt="1. Lens distortion removed"><br><sub>1. Lens distortion removed</sub></td><td width="50%" align="center"><img src="Output_Images/output_16_0.png" width="100%" alt="2. Colour channel thresholds"><br><sub>2. Colour channel thresholds</sub></td></tr>
<tr><td width="50%" align="center"><img src="Output_Images/output_18_0.png" width="100%" alt="3. Combined colour and gradient mask"><br><sub>3. Combined colour and gradient mask</sub></td><td width="50%" align="center"><img src="Output_Images/output_31_8.png" width="100%" alt="4. Lane found and drawn back"><br><sub>4. Lane found and drawn back</sub></td></tr>
</table>

The radius of curvature comes from the fitted polynomial $x = Ay^2 + By + C$:

$$R = \frac{\left(1 + (2Ay + B)^2\right)^{3/2}}{|2A|}$$

converted from pixels to metres with the lane width (3.7 m) and dashed-line length.

The processed video is [`Project_video_Submit.mp4`](Project_video_Submit.mp4), and the full write-up is in [`Advanced Lane Finding Report.pdf`](Advanced%20Lane%20Finding%20Report.pdf) and [`Pipeline.md`](Pipeline.md).

### Run it

```bash
git clone https://github.com/sharathsrini/Advance-Lane-Detection.git
cd Advance-Lane-Detection
pip install opencv-python numpy matplotlib moviepy jupyter
jupyter notebook "Project-Advance Lane Detection.ipynb"
```

Built during the Udacity Self-Driving Car Engineer Nanodegree. For the simpler straight-line version see [Lane Detection Using Computer Vision](https://github.com/sharathsrini/Lane-Detection-Using-Computer-Vision).

### Credits

A project of Udacity's Self-Driving Car Engineer Nanodegree. The brief, the calibration images and the road videos are Udacity's.

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
