import sys
import h5py
import cv2
import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
#from PyQt6.QtCore import Qt
#from PyQt6.QtWidgets import (QApplication, QMainWindow,
#                            QWidget, QVBoxLayout, 
#                            QSlider, QLabel)

#---Constant Variables----
HEAD_NODE = 0
BODY_NODE = 4 #mid_body three
PPU = 1
SMOOTH_WIN = 1
FISH_COLORS = [(255, 120, 0), (0, 170, 255)]
#---

def angle_wrap(x):
    return(x + 180) % 360 - 180

def get_tracks(file_path):
    with h5py.File(file_path, "r") as f:
        locs = f["tracks"][:].T
        names = [n.decode() if isinstance(n, bytes) else n for n in f["node_names"][:]]
        n_frames, n_nodes, _ ,n_tracks = locs.shape
        flat = pd.DataFrame(locs.reshape(n_frames, -1))
        flat = flat.interpolate(limit_direction="both")
        return flat.to_numpy().reshape(locs.shape), names

def smoove(x, win):
    if win <= 100:
        return x
    k = np.ones(win) / win
    return np.convolve(np.pad(x, (win // 2, win - 1 - win // 2),
            mode="edge"),k,mode="valid")


def compute_speed(centroid, fps, smooth_window=1):
    n_frames = centroid.shape[0]
    n_fish = centroid.shape[2]

    speed = np.zeros((n_frames, n_fish))

    for fish in range(n_fish):
        x = centroid[:, 0, fish]
        y = centroid[:, 1, fish]

        dx = np.diff(x)
        dy = np.diff(y)

        distance_Per_Frame =  np.sqrt(dx**2 + dy**2)

        speed_Per_Second = distance_Per_Frame * fps

        speed_Per_Second = smoove(speed_Per_Second, smooth_window)

        speed[1:, fish] = speed_Per_Second

    return speed

def compute_heading(locs, head_node, body_node):
    n_frames = locs.shape[0]
    n_fish = locs.shape[3]

    heading = np.zeros((n_frames,n_fish))

    for fish in range(n_fish):
        head_x = locs[:, head_node, 0, fish]
        head_y = locs[:, head_node, 1, fish]
        body_x = locs[:, body_node, 0, fish]
        body_y = locs[:, body_node, 1, fish]

        dx = head_x - body_x
        dy = head_y - body_y

        angle_Radians = np.arctan2(dy, dx)

        heading[:, fish] = np.degrees(angle_Radians)

    return heading

def compute_distance(centroid):
    fish0_x = centroid[:, 0, 0]
    fish0_y = centroid[:, 1, 0]

    fish1_x = centroid[:, 0, 1]
    fish1_y = centroid[:, 1, 1]

    dx = fish1_x - fish0_x
    dy = fish1_y - fish0_y

    distance_from_fish = np.sqrt(dx**2 + dy**2)

    return distance_from_fish

def compute_metrics(locs, fps):
    n_frames = locs.shape[0]
    cent = locs.mean(axis=1)
    cent = cent / PPU


    speed = compute_speed(cent, fps, SMOOTH_WIN)
    heading = compute_heading(locs, HEAD_NODE, BODY_NODE)

    dvec = cent[:, :,1] - cent[:, :, 0]
    distance = compute_distance(cent)
    bearing = np.degrees(np.arctan2(dvec[:, 1], dvec[:, 0]))

    return dict(
        cent=cent,
        speed=speed,
        heading=heading,
        distance=distance,
        heading_diff=angle_wrap(heading[:, 0] - heading[:, 1]),
        bearing_rel=angle_wrap(bearing - heading[:, 0])

    )


class Dashboard(QtWidgets.QWidget):
    def __init__(self, video_path, file_path):
        super().__init__()
        self.setWindowTitle("Fish Playback")
        self.setFixedSize(1500, 800)
        self.cap = cv2.VideoCapture(video_path)
        self.fps = 30
        self.n_video = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.locs, self.node_names = get_tracks(file_path)
        self.n_frames = min(self.n_video, self.locs.shape[0])

        self.m = compute_metrics(self.locs, self.fps)
        self.t = np.arange(self.locs.shape[0]) / self.fps
        self.frame = 0
        self.playing = False

        self._model_ui()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.show_frame(0)
        print("video frames:", self.n_video, "| track frames:", self.locs.shape[0])

    def _model_ui(self):

        root = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()

        self.video_label = QtWidgets.QLabel()
        self.video_label.setMinimumSize(600, 400)
        self.video_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.video_label, 1)

        controls = QtWidgets.QHBoxLayout()
        self.btn = QtWidgets.QPushButton("Play")
        self.btn.clicked.connect(self.toggle)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, self.n_frames - 1)
        self.slider.valueChanged.connect(self._slider_moved)
        self.lbl = QtWidgets.QLabel("0.00 s")
        controls.addWidget(self.btn)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.lbl)
        left.addLayout(controls)
        root.addLayout(left, 3)

        gl = pg.GraphicsLayoutWidget()
        root.addWidget(gl, 2)
        pens = [pg.mkPen(c, width=2) for c in FISH_COLORS]

        # self.traj = gl.addPlot(title="Trajectory")
        # self.traj.setAspectLocked(True)
        # self.traj.invertY(True) 
        self.dots, self.trails = [], []

        for i in range(2):
            # self.traj.plot(self.m["cent"][:, 0, i], self.m["cent"][:, 1, i],
            #                pen=pg.mkPen(FISH_COLORS[i] + (60,), width=1))
            # self.trails.append(self.traj.plot(pen=pens[i]))
            d = pg.ScatterPlotItem(size=12, brush=pg.mkBrush(FISH_COLORS[i]))
            # self.traj.addItem(d)
            self.dots.append(d)
 
        self.cursors = []

        self._time_plot(gl, "Speed", "units/s", [self.m["speed"][:, 0], self.m["speed"][:, 1]], pens)
        self._time_plot(gl, "Distance between fish", "units", [self.m["distance"]], [pg.mkPen("w", width=2)])
        # self._time_plot(gl, "Heading difference (deg)", "deg", [self.m["heading_diff"]], [pg.mkPen("y", width=2)])
        self._time_plot(gl, "Fish 1 position relative to fish 0's nose (deg)", "deg",
                        [self.m["bearing_rel"]], [pg.mkPen("c", width=2)])

    def _time_plot(self, gl, title, unit, series,pens):
        gl.nextRow()
        p = gl.addPlot(title=title)
        p.setLabel("left", unit)
        p.setLabel("bottom", "time (s)")
        for s, pen in zip(series, pens):
            p.plot(self.t, s, pen=pen)
        cur = pg.InfiniteLine(angle=90, pen=pg.mkPen("r", width=2))
        p.addItem(cur)
        self.cursors.append(cur)
      
        p.scene().sigMouseClicked.connect(lambda ev, p=p: self._seek_click(ev, p))

    def _seek_click(self, ev, plot):
        if plot.sceneBoundingRect().contains(ev.scenePos()) and plot is not self.traj:
            x = plot.vb.mapSceneToView(ev.scenePos()).x()
            self.slider.setValue(int(np.clip(x * self.fps, 0, self.n_frames - 1)))


    def toggle(self):
        self.playing = not self.playing
        self.btn.setText("Pause" if self.playing else "Play")
        if self.playing:
            self.timer.start(int(1000 / self.fps))
        else:
            self.timer.stop()

    def _tick(self):
        if self.frame >= self.n_frames - 1:
            self.toggle()
            return
        self.slider.setValue(self.frame + 1)
    
    def _slider_moved(self, v):
        self.show_frame(v)

    def show_frame(self, index):
        self.frame = index
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, img = self.cap.read()
        if not ok:
            return

        # for i in range(2):
        #     col = tuple(int(c) for c in FISH_COLORS[i][::-1])
        #     for n in range(self.locs.shape[1]):
        #         x, y = self.locs[index, n, :, i]
        #         cv2.circle(img, (int(x), int(y)), 4, col, -1)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )

        self.video_label.setPixmap(pix)

        tnow = self.t[index]

        for c in self.cursors:
            c.setValue(tnow)
        trail_len = int(self.fps * 10)
        s = max(0, index - trail_len)

        for i in range(2):
            self.dots[i].setData([self.m["cent"][index, 0, i]], 
                                 [self.m["cent"][index, 1, i]])
            # self.trails[i].setData(self.m["cent"][s:index + 1, 0, i],
            #                        self.m["cent"][s:index + 1, 1, i])
            
        self.lbl.setText(f"{tnow:.2f} s")

    

if __name__ == "__main__":
    if len(sys.argv) !=3:
        print("improper argument count")
        sys.exit(1)

    app = QtWidgets.QApplication(sys.argv)
    win = Dashboard(sys.argv[1], sys.argv[2])
    win.resize(800,600)
    win.show()

    sys.exit(app.exec())
