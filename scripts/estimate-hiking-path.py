"""Estimate a travel path from a dense 10 fps hike and preview it against the source."""
import argparse
from pathlib import Path
import subprocess
import cv2
import imageio_ffmpeg
import numpy as np
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--folder', type=Path, default=Path('data/reconstruction/hiking-1080p10-dense'))
parser.add_argument('--video', type=Path, default=Path('data/atoSBS5R6Ag_0120_0180_1080p10.mp4'))
args = parser.parse_args()

folder = args.folder
poses = np.loadtxt(folder / 'all-frame-poses.txt')
t, xyz = poses[:, 0], poses[:, 1:4]
assert len(t) == 600 and np.allclose(np.diff(t), .1)
cam = Rotation.from_quat(poses[:, 4:]).as_matrix()
def unit(v):
    return v / np.linalg.norm(v)
up = unit(-np.median(cam[:, :, 1], axis=0))
forward = unit(cam[0, :, 2] - up * (up @ cam[0, :, 2]))
right = np.cross(forward, up)
basis = np.column_stack((right, forward))
def fit(half_width):
    path, velocity = [], []
    for time in t:
        offset = t - time
        keep = abs(offset) <= half_width + 1e-6
        dt = offset[keep]
        weights = np.exp(-.5 * (dt / (.7 * half_width))**2)
        design = np.column_stack((np.ones_like(dt), dt))
        # Reweight isolated deviations before estimating the local tangent.
        w = weights
        for _ in range(3):
            a = np.sqrt(w)[:, None]
            intercept, slope = np.linalg.lstsq(a*design, a*xyz[keep], rcond=None)[0]
            error = np.linalg.norm(xyz[keep] - intercept - dt[:, None]*slope, axis=1)
            w = weights * np.minimum(1, (np.median(error)*1.5+1e-8)/(error+1e-8))
        path.append(intercept); velocity.append(slope)
    return np.array(path), np.array(velocity)
for half in (.25,.4,.6):
    path, vel = fit(half)
    print('window, median adjustment:',2*half,np.median(np.linalg.norm(path-xyz,axis=1)))
path, vel = fit(.4)
horizontal = vel - (vel@up)[:, None]*up
speed = np.linalg.norm(horizontal,axis=1)
noise = np.median(np.linalg.norm((xyz-path)@basis,axis=1))
valid = speed*.8 > max(3*noise,.1*np.median(speed)*.8)
heading = np.full_like(horizontal,np.nan)
heading[valid] = horizontal[valid]/speed[valid,None]
np.savetxt(folder/'walking-path-10fps.csv',np.column_stack((t,path,heading,valid.astype(int))), delimiter=',',fmt=['%.3f']+['%.8f']*6+['%d'], header='seconds,x,y,z,travel_dir_x,travel_dir_y,travel_dir_z,heading_valid',comments='')
src=cv2.VideoCapture(str(args.video))
out=folder/'walking-path-preview.mp4'
enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1280x540','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
uv=(path@basis)*[1,-1]
scale=min(260/max(np.ptp(uv[:,0]),.01),370/max(np.ptp(uv[:,1]),.01))
xy=np.rint((uv-(uv.max(0)+uv.min(0))/2)*scale+[160,260]).astype('int32')
for i in range(len(t)):
    ok,im=src.read()
    assert ok
    panel=np.full((540,320,3),22,np.uint8)
    cv2.polylines(panel,[xy],False,(80,80,80),2,cv2.LINE_AA)
    green=(110,225,110); blue=(245,180,75)
    cv2.polylines(panel,[xy[:i+1]],False,green,3,cv2.LINE_AA)
    for vector,color,length in [(cam[i,:,2],blue,32),(heading[i],green,23)]:
        if np.isfinite(vector).all():
            vec=vector@basis*[1,-1]
            if np.linalg.norm(vec)>.01:
                tip=np.rint(xy[i]+length*unit(vec)).astype(int)
                cv2.arrowedLine(panel,tuple(xy[i]),tuple(tip),color,2,cv2.LINE_AA,tipLength=.35)
    cv2.circle(panel,tuple(xy[i]),3,(255,255,255),-1)
    for label,y,color in [('Walking path',38,(235,235,235)),('Travel direction',480,green),('Camera direction',508,blue)]:
        cv2.putText(panel,label,(18,y),0,.65,color,1,cv2.LINE_AA)
    enc.stdin.write(np.hstack((cv2.resize(im,(960,540)),panel)).tobytes())
enc.stdin.close()
assert enc.wait()==0
check=cv2.VideoCapture(str(out))
assert int(check.get(7))==len(t)
print('valid headings',valid.sum(),'of',len(t))
