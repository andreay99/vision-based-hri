"""Build the project report from real output files. Optional: pip install reportlab."""
import csv,json,math,os,re,sys
from pathlib import Path
from xml.sax.saxutils import escape
import cv2
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph,Table,TableStyle

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'docs/Team1_Report_and_Run_Guide.pdf';DATA=ROOT/'results'
def get(name):return json.loads((DATA/name).read_text())
b=get('benchmark.json');modes={k:get(k+'_demo.json') for k in ('gesture','motion','handclip')};checks=get('checks.json')
sans,bold,italic='Helvetica','Helvetica-Bold','Helvetica-Oblique'
fdir=Path(os.environ.get('REPORT_FONT_DIR','/nonexistent'))
if (fdir/'calibri.ttf').is_file():
    sans,bold,italic='ReportCalibri','ReportCalibri-Bold','ReportCalibri-Italic'
    for nm,f in [(sans,'calibri.ttf'),(bold,'calibrib.ttf'),(italic,'calibrii.ttf')]:pdfmetrics.registerFont(TTFont(nm,str(fdir/f)))
    pdfmetrics.registerFontFamily(sans,normal=sans,bold=bold,italic=italic,boldItalic=bold)
C=canvas.Canvas(str(OUT),pagesize=letter);C.setTitle('Vision-based human–robot interaction: results and run guide');C.setAuthor('Team 1 | New Jersey Institute of Technology')
L=47;W=518;Y=0;page=0
def st(font,sz,lead):return ParagraphStyle('r',fontName=font,fontSize=sz,leading=lead,textColor=colors.black,alignment=TA_LEFT)
def pt(s,style):
    return Paragraph(s,style)
def para(s,style=None,gap=8):
    global Y
    obj=pt(s,style or st(sans,11.6,15));_,h=obj.wrap(W,1000);obj.drawOn(C,L,Y-h);Y-=h+gap
def head(s):para(s,st(bold,14,17),5)
def caption(s):para(s,st(italic,10.15,12.5),9)
def top(num,title,sub):
    global Y,page
    page=num;C.setFont(sans,10);C.drawString(L,752,'NJIT   /   CS 485 Physical AI   /   Team 1');C.drawRightString(L+W,752,'Project report and run guide')
    C.line(L,742,L+W,742);Y=724;para(title,st(bold,23,27),5);para(sub,st(italic,11.5,14),14)
def end():
    if Y<42:raise ValueError(f'Page {page} overflow at {Y:.1f}')
    C.setFont(sans,9);C.drawString(L,29,'Vision-Based Human–Robot Interaction');C.drawRightString(L+W,29,f'{page} / 6');C.showPage()
def table(headers,rows,widths,sz=10.4):
    global Y
    dat=[[pt(escape(str(v)),st(bold if i==0 else sans,sz,sz+2.3)) for v in row] for i,row in enumerate([headers,*rows])]
    tab=Table(dat,colWidths=widths);tab.setStyle(TableStyle([('GRID',(0,0),(-1,-1),.55,colors.black),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    _,h=tab.wrap(W,1100);tab.drawOn(C,L,Y-h);Y-=h+10
def figure(name,height):
    global Y
    im=Image.open(DATA/'figures'/name).convert('L');ar=im.width/im.height;w=min(W,height*ar);h=w/ar;C.drawImage(ImageReader(im),L+(W-w)/2,Y-h,w,h);Y-=h+3
def link(label,url):return f'<link href="{escape(url)}"><u>{escape(label)}</u></link>'
def code(lines):
    global Y
    C.setFont('Courier',9.15);h=11.8*len(lines)+11;C.rect(L,Y-h,W,h)
    for i,line in enumerate(lines):C.drawString(L+8,Y-12-11.8*i,line)
    Y-=h+8
def frame(mode,sec):
    cap=cv2.VideoCapture(str(DATA/(mode+'_demo.mp4')));cap.set(cv2.CAP_PROP_POS_MSEC,1000*sec);ret,im=cap.read();cap.release()
    if not ret:raise ValueError('Cannot read demo '+mode)
    return ImageReader(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)))
def small_frames():
    global Y
    wi=251;hi=wi*600/960
    for i,(mode,sec) in enumerate([('gesture',6.6),('motion',6.5)]):C.drawImage(frame(mode,sec),L+267*i,Y-hi,wi,hi)
    Y-=hi+6

top(1,'Vision-based human–robot interaction','Gesture commands and arm-motion control using an ordinary webcam')
para('<b>Andrea Yanez Soto, Anthony Chahla, and Hari Om Sah</b><br/>New Jersey Institute of Technology',gap=14)
head('What we wanted to find out')
para('Can someone guide a robot arm with a laptop camera, and would they prefer pointing or moving their arm? We built both interfaces around one simulated Franka Panda so the robot and the task stay the same. Our tests answer the first question for recorded RGB input. A local webcam trial and a comparison with volunteers are still needed to answer the second.')
head('What each mode does')
table(['Mode','What the person does','What the robot does'],[
 ['Gesture commands','Point left, right, up, or down. Show an open palm, a fist, or a V.','Move across the plane, hold position, close the gripper, or open it.'],
 ['Arm motion','Hold a neutral pose, then move the right wrist. Both shoulders, the right elbow and the wrist must be visible.','Map the wrist relative to the shoulder into a tool position. Height and tool orientation stay fixed.']],[93,205,220])
head('How a picture becomes a movement')
para('OpenCV reads the latest frame. MediaPipe estimates hand or body landmarks [1–4]. Our code turns them into a direction or target. A shared controller checks tracking, limits the requested speed and computes joint targets. PyBullet then moves the seven arm joints and two fingers [5]. The dashboard displays both the image and the measured tool position.')
para('The physical task is reaching in open space. A direction on screen moves the tool along the robot’s working plane. For example, “up” increases its y coordinate while its height stays at 0.40 m. In the gripper demo, you can see the fingers move without making a claim about grasping an object.')
head('What we actually ran')
para('We ran new controller trials, a separate photo evaluation, and three recorded demonstrations. We also exercised the desktop interface using file input. These runs used our new codebase. No team webcam, physical robot or participant ratings were available for this report.')
end()

top(2,'Two ways to reach the same targets','The robot, starting pose, speed limit and success rule are shared.')
head('Control choices that matter')
para('Gesture mode checks which fingers are extended and uses the index direction in the displayed image. The command filter requires five matching frames, or two for an open palm. A new or unknown shape pauses the direction command immediately. A held fist or V sends a gripper event once.')
para('Arm mode uses both shoulders to set scale and the median of 12 valid right-wrist positions as neutral. It maps wrist displacement into the plane and blends each new target with the previous one. The simulated arm solves inverse kinematics for its own joints; it does not copy human joint angles.')
table(['Control or test setting','Used in this build'],[
 ['Workspace and start','x = 0.35–0.60 m; y = −0.16 to +0.16 m; z = 0.40 m. Home is (0.475, 0, 0.40) m.'],
 ['Rate and solver','Reference speed ≤0.12 m/s; physics steps of 1/240 s. Reject joint-limit violations or unsuitable forward-kinematics checks.'],
 ['Operator input','Hold E or Space to move. Release it to pause. S latches stop. Lost/stale tracking or a mode change requires a fresh enable. Input older than 0.25 s is stale.'],
 ['Shared reaching task','Six targets: x = 0.380, 0.475, or 0.570 m; y = −0.12 or +0.12 m. Stay within 0.03 m continuously for 0.5 s. Timeout: 20 s.']],[153,365])
head('What the controller trials can tell us')
para('Each mode started at home and attempted all six targets twice: 24 scripted trials. The gesture driver requested one axis at a time and then held. The motion driver supplied the final position directly. Both used the same controller. That difference in input path matters when reading the times below.')
table(['Mode','Completed','Median time incl. dwell','Median final model error'],[[m.title(),f"{v['success']} / {v['n']}",f"{v['median_seconds']:.2f} s",f"{v['median_final_mm']:.3f} mm"] for m,v in b['reaching']['per_mode'].items()],[119,95,154,150])
caption('These repeats check reproducibility on a fixed model. A shorter scripted path does not show which method a person would find faster or easier.')
end()

top(3,'What the tests showed','The scores below come from saved predictions and measured robot trajectories.')
head('Gesture recognition on photographs')
d=b['images'];para(f"The final set contained five distinct photographs per command. The system identified {d['correct']} of {d['labelled']} correctly ({100*d['correct']/d['labelled']:.1f}%). Five hands were missed and three signs were left unclassified. Two of five additional ring-shaped signs were classified as fists.")
figure('confusion.png',176)
caption('Figure 1. Rows are the expected signs and columns are the predictions. “No hand” and “unknown” both count as misses on intended commands. Dots represent zero.')
para('The V sign was the hardest intended gesture: only two of five photos were recognized. A useful next test is to vary finger spacing and hand angle with real users. The directional cases use different upright index photos rotated in the image plane; they do not represent four groups of people naturally pointing at a webcam. This small check is not a population accuracy estimate.')
figure('trajectories.png',162)
caption('Figure 2. Top views of the first repeat of all six targets in each mode. The square is home; each circle is a 3 cm acceptance area. The recorded paths show the difference between axis-by-axis commands and a direct position target.')
end()

top(4,'Watch the camera-to-robot path','The videos show actual tracker predictions alongside the simulated robot.')
small_frames()
caption('Figure 3. Frames from two of the supplied demonstrations: a fist closes the gripper (left) and a right-wrist movement guides the tool (right). The full videos show the movement and the tracking feedback.')
head('Three demonstrations you can replay')
para('The combined video opens with a recorded hand. The tracker produces an upward command and the tool moves on the plane. Next, a fixed sequence of photographs triggers all seven commands. The tool reaches T6 and holds within the target for 0.5 s; the fingers then close and reopen. Finally, a recorded exercise drives the tool from right-wrist movement.')
table(['Input','Usable / total frames','Median delay','95th percentile'],[[name,f"{modes[k]['valid_frames']} / {modes[k]['frames']}",f"{modes[k]['median_ms']:.1f} ms",f"{modes[k]['p95_ms']:.1f} ms"] for name,k in [('Recorded hand','handclip'),('Seven-sign photo sequence','gesture'),('Recorded arm movement','motion')]],[173,134,104,107])
caption('Single-machine wall-clock delay from an already decoded frame through motor-command submission. It excludes exposure, video decoding, rendering, display and robot travel. Five-frame confirmation adds about 200 ms from first to fifth matching frame at 20 fps. A usable hand frame can still have an unknown gesture.')
z=modes['motion'];para(f"The recorded arm moved the tool through {z['xyz_span_mm'][0]:.0f} mm along x and {z['xyz_span_mm'][1]:.0f} mm along y. Its height changed by less than 0.1 mm in the model. The recording had {z['tracking_loss_episodes']} tracking-loss episodes. The replay uses a scripted enable release and re-press after tracking returns; the webcam app requires the operator to do that.")
head('What has been verified')
para(f"All {checks['unit_tests']} automated tests passed. A separate validator recalculated target dwell, speed and error from the traces, checked every photo score, decoded all three MP4 files and compared frame counts with the logs. The result files keep unsuccessful detections as well as successful ones.")
end()

top(5,'Run it on your laptop','Start in the extracted project folder, where you can see run.py and README.md.')
head('1. Install the software and models')
para('Use 64-bit Python 3.11 and a fresh virtual environment. On Apple silicon or Linux, start with the commands below. Windows PowerShell and Intel Mac instructions are in README.md. If PyBullet asks for a compiler, the README gives a Miniforge route using a prebuilt package.')
code(['python3.11 -m venv .venv','source .venv/bin/activate','python -m pip install -r requirements.txt','python run.py setup','python run.py doctor'])
para('Setup downloads the two official models and checks their hashes. Doctor loads both trackers and opens the Panda at home. The provided videos can be watched without installing any software.')
head('2. Test the saved evidence or regenerate it')
code(['python run.py test','python run.py validate','python run.py verify-demos','python run.py bench --out runs/bench','python run.py demo --mode all --out runs/demos','python run.py verify-demos --out runs/demos'])
para('The first three commands check the provided build and evidence. The last three reproduce the experiments in new folders. Timings depend on your processor. Raw predictions, trajectories, processing times and gripper openings are saved as CSV files.')
head('3. Use your webcam')
code(['python run.py live --mode gesture','python run.py live --mode motion'])
para('Keep the dashboard focused. E and Space both enable movement. Start with both released, wait for tracking, then hold Space to move. The rightward point should move the dot right in the small plan view. In motion mode, keep both shoulders and your right arm visible while calibrating. G/M switches modes in practice, C recalibrates, S stops, R resets with Space released, and Q exits.')
para('To record your own dashboard, add <b>--record team_demo.mp4</b>. With recording off, the app saves numeric logs and no webcam images. If the device is not found, allow camera access, close other camera apps or try <b>--camera 1</b>.')
end()

top(6,'What remains for the team','The open question is how it feels to control the arm in person.')
head('Run the proposed comparison')
para('Start with a local webcam pilot. Then invite 6–8 adult volunteers, use anonymous IDs, and give equal practice in both modes. Odd IDs start with gestures; even IDs start with arm motion. Each person gets five prompts per gesture and six targets twice per mode. The two modes use the same target orders for that person.')
para('For each mode, record success, completion time, final error, tracking loss, unwanted commands and software delay. Ask about ease and effort on 1–5 scales, then ask which mode the person would choose and why. A timeout or abort stays in the denominator. The study guide gives the prompts and exact commands.')
code(['python run.py live --participant P01 --protocol labels','python run.py live --participant P01 --protocol reach --mode gesture','python run.py live --participant P01 --protocol reach --mode motion','python run.py analyse --out sessions'])
para('The volunteers, ratings and local webcam trial are still outstanding. The current evidence shows that real image input can drive both modes in simulation. It does not establish which mode is easier, how the system performs across different people and rooms, or how a physical robot would behave.')
head('References and credits')
for s in [
'[1] Zhang et al. (2020). '+link('MediaPipe Hands: On-device Real-time Hand Tracking','https://arxiv.org/abs/2006.10214')+'.',
'[2] Bazarevsky et al. (2020). '+link('BlazePose: On-device Real-time Body Pose Tracking','https://arxiv.org/abs/2006.10204')+'.',
'[3–4] Google AI Edge. '+link('Hand Landmarker','https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python')+' and '+link('Pose Landmarker','https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python')+'; '+link('OpenCV video input','https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html')+'.',
'[5] Bullet Physics. '+link('PyBullet and the Panda arm','https://pypi.org/project/pybullet/3.2.7/')+'.',
'Images: '+link('Ankara Ayrancı Anadolu High School Sign Language Digits Dataset','https://github.com/ardamavi/Sign-Language-Digits-Dataset')+' (Z. Dikle and A. Mavi); '+link('Rock-Paper-Scissors Images','https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors')+' by Julien de la Bruère-Terreault (CC BY-SA 4.0).',
'Recordings: '+link('Google AI Edge sample','https://github.com/google-ai-edge/mediapipe-samples')+' and '+link('Side Straddle Hops','https://www.dvidshub.net/video/551825/side-straddle-hops')+' by CPT Matthew Holfinger (DVIDS, public domain). The people in these clips did not participate in this project. File-level credits and changes are in docs/SOURCES.md.']:
    para(s,st(sans,10.6,13.3),5)
end();C.save();print(OUT)
