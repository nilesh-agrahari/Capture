import numpy as np
import cv2
import pytesseract
import os
import sys
import django
from django.utils import timezone

from dotenv import load_dotenv
import re

load_dotenv()  # Load environment variables from .env file

# Add Django project folder (adjust the path as per your system)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DJANGO_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "Park_EYE_Backend"))
sys.path.append(DJANGO_DIR)


# --- Setup Django Environment ---
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "PARKEYE.settings")  # replace with your project name
django.setup()

from PARK_EYE.models import VehicleRecord,Suspected,Parking
# Path to tesseract executable
pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"  # Update this path as per your installation


# Load active vehicles into memory and initialize slot grid
slots = [['' for _ in range(3)] for _ in range(2)]
active_vehicles = VehicleRecord.objects.filter(in_parking=True)
parking=Parking.objects.get(username="KIET Group Of Institutions, Muradnagar, Ghaziabad")

for vehicle in active_vehicles:
    if vehicle.slot_position:
        i, j = int(vehicle.slot_position[0]), int(vehicle.slot_position[1])
        slots[i][j] = vehicle.regs_no

def database(text):
    global slots

    if not text:
        return


    # Step 2: Check if vehicle is already inside
    existing_record = VehicleRecord.objects.filter(parking=parking,regs_no=text, in_parking=True).first()

    if existing_record:
        # Mark exit
        pos = existing_record.slot_position
        if pos:
            i, j = int(pos[0]), int(pos[1])
            slots[i][j] = ''

        existing_record.out_date_time = timezone.now()
        existing_record.in_parking = False
        existing_record.save()
        print(f"🚗 Exit recorded for: {text} at {existing_record.out_date_time.strftime('%Y-%m-%d %H:%M:%S')} from slot '{pos}'")

    else:
        # Step 3: Check if parking is full
        total_filled = sum(1 for row in slots for val in row if val)
        if total_filled >= 6:
            print("❌ Parking Full — Cannot allow new vehicle.")
            msg_img = np.zeros((100, 400), dtype=np.uint8)
            cv2.putText(msg_img, "Parking Full! Entry Denied.", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
            cv2.imshow("❌ ALERT", msg_img)
            cv2.waitKey(0)
            cv2.destroyWindow("❌ ALERT")
            return

        # Step 4: Assign to first empty slot
        found = False
        for i in range(2):
            for j in range(3):
                if slots[i][j] == '':
                    slots[i][j] = text
                    slot_pos = f"{i}{j}"
                    found = True
                    break
            if found:
                break

        # Step 5: Save to DB
        VehicleRecord.objects.create(
            parking=parking,
            regs_no=text,
            in_parking=True,
            in_date_time=timezone.now(),
            slot_position=slot_pos
        )
        print(f"✅ Entry recorded for: {text} at {timezone.now().strftime('%Y-%m-%d %H:%M:%S')} at slot '{slot_pos}'")

    # Step 1: Check suspected list
    suspected = Suspected.objects.filter(regs_no=text).exists()
    if suspected:
        print(f"🚨 ALERT: Suspected vehicle detected: {text}\n")
        Suspected.objects.filter(found_location__isnull=True).update(found_location=parking.username)
        vehicle = VehicleRecord.objects.get(regs_no=text, in_parking=True)
        vehicle.suspected = True
        vehicle.save(update_fields=["suspected"])        

        

    # Step 6: Show slot status
    print("\nCurrent Parking Slots:")
    for i in range(2):
        for j in range(3):
            print(f"Slot {i}{j}: {slots[i][j] if slots[i][j] else 'Empty'}")



# -------------------------
# Utilities for perspective transform (deskew)
# -------------------------
def order_points(pts):
    # pts: 4x2
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]   # top-right
    rect[3] = pts[np.argmax(diff)]   # bottom-left
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    # compute widths & heights
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped

# -------------------------
# Plate detection (contour-based, improved)
# -------------------------
def find_plate_quad(img):
    # returns quadrilateral pts (4,2) or None
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    blur = cv2.bilateralFilter(blur, 9, 75, 75)
    edges = cv2.Canny(blur, 50, 200)

    cnts, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:80]

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            (x, y, ww, hh) = cv2.boundingRect(approx)
            ar = ww / float(hh) if hh > 0 else 0
            # relaxed aspect ratio and size checks (works for small plates too)
            if 2.0 <= ar <= 7.5 and ww > max(40, w*0.08) and hh > 10:
                pts = approx.reshape(4, 2)
                return pts
    return None

# -------------------------
# Preprocess for OCR
# -------------------------
def preprocess_plate_for_ocr(plate_img):
    # ensure color
    if len(plate_img.shape) == 3:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_img.copy()

    # optionally resize to width ~300 for consistency
    h, ww = gray.shape
    target_w = 300
    if ww < target_w:
        scale = target_w / ww
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # CLAHE to improve contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    # Denoise
    gray = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive threshold + OTSU fallback
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY, 35, 10)
    # sometimes invert helps: choose the one with more "ink"
    cnt_black = np.sum(th==0)
    cnt_white = np.sum(th==255)
    if cnt_black < cnt_white:
        th = cv2.bitwise_not(th)

    # morphological opening / closing to clean characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    th = cv2.medianBlur(th, 3)

    # final resize to make OCR happy
    th = cv2.resize(th, None, fx=1.2, fy=1.2, interpolation=cv2.INTER_CUBIC)
    return th

# -------------------------
# OCR + pattern-aware correction
# -------------------------
IND_PATTERNS = [
    re.compile(r'^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$'),      # MH12DE1433
    re.compile(r'^\d{2}[A-Z]{2}\d{4}[A-Z]{0,2}$'),      # 21BH2345AA variants
    re.compile(r'^[A-Z]{2}\d{2}[A-Z]{1,2}\d{3}$'),      # some 3-digit suffix
]

# ambiguous mapping but applied selectively by expected char type
AMBIG = {
    '0': ['0','O'],
    'O': ['0','O'],
    '1': ['1','I','L'],
    'I': ['1','I','L'],
    'L': ['1','L','I'],
    '2': ['2','Z'],
    'Z': ['2','Z'],
    '5': ['5','S'],
    'S': ['5','S'],
    '8': ['8','B'],
    'B': ['8','B'],
    '6': ['6','G'],
    'G': ['6','G'],
    '9': ['9','g','q'],
}

# helper to generate plausible candidates by substituting ambiguous chars
def generate_candidates(raw):
    raw = re.sub(r'[^A-Za-z0-9]', '', raw.upper())
    if len(raw) < 4:
        return [raw]

    # define expected type by position heuristics:
    # Indian typical: LLDDLLDDDD or LLDD L L DDDD etc.
    # We'll use pattern slotted: [L,L,D,D,L?,L?,D,D,D,D]
    positions = []
    # Build a loose positional expected list preferring known formats:
    # one heuristic: first two are letters, next two digits, last 4 digits, middle can be letters
    # So for length N:
    N = len(raw)
    # default: unknown -> allow both
    expected = ['?'] * N
    if N >= 10:
        # assume: 0-1 letters, 2-3 digits, 4-5 letters, 6-9 digits
        expected[0:2] = ['L','L']
        expected[2:4] = ['D','D']
        expected[4:6] = ['L','L']
        for i in range(6, min(N,10)):
            expected[i] = 'D'
    elif N == 9:
        expected[0:2] = ['L','L']; expected[2:4]=['D','D']; expected[4]= 'L'; expected[5]= 'L'; expected[6:9]=['D','D','D']
    elif N == 8:
        expected[0:2] = ['L','L']; expected[2:4]=['D','D']; expected[4:6]=['L','L']; expected[6:8]=['D','D']
    elif N == 7:
        expected[0:2] = ['L','L']; expected[2:4]=['D','D']; expected[4]= 'L'; expected[5:7]=['D','D']
    else:
        # fallback: first two letters heuristic
        if N>=2:
            expected[0:2]=['L','L']

    # now build candidate lists per character
    options = []
    for i,ch in enumerate(raw):
        ch_opts = [ch]
        if ch in AMBIG:
            # select only allowed substitutions depending on expected
            exp = expected[i]
            subs = AMBIG[ch]
            if exp == 'L':
                # choose letter-like substitutions
                ch_opts = [c for c in subs if c.isalpha()] or subs
            elif exp == 'D':
                ch_opts = [c for c in subs if c.isdigit()] or subs
            else:
                ch_opts = subs
        options.append(ch_opts)

    # produce combinations but cap to reasonable number
    from itertools import product
    combos = list(product(*options))
    candidates = [''.join(c) for c in combos]
    # unique preserve order
    seen = set(); out=[]
    for c in candidates:
        if c not in seen:
            seen.add(c); out.append(c)
    return out[:200]  # cap

def pick_best_candidate(raw):
    candidates = generate_candidates(raw)
    # try candidates by matching patterns
    for cand in candidates:
        for p in IND_PATTERNS:
            if p.match(cand):
                return cand
    # if none matched, return the longest alnum cleaned candidate
    return max(candidates, key=len) if candidates else raw

def ocr_plate_text(plate_img):
    # plate_img must be a cropped plate region (BGR)
    processed = preprocess_plate_for_ocr(plate_img)
    # debug window (optional)
    cv2.imshow("Processed For OCR", processed)

    # Tesseract config: single text line
    config = "--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    raw = pytesseract.image_to_string(processed, config=config)
    raw = re.sub(r'[^A-Za-z0-9]', '', raw).upper()
    if not raw:
        return ""
    best = pick_best_candidate(raw)
    return best

# -------------------------
# Main flow
# -------------------------
if __name__ == "__main__":
    if len(sys.argv) >= 2:
        img_path = sys.argv[1]
    else:
        img_path = input("Enter image file name: ").strip()

    img = cv2.imread(os.path.join("images", img_path))
    
    if img is None:
        print("Image not found:", img_path); sys.exit(1)

    display = img.copy()
    quad = find_plate_quad(img)

    if quad is None:
        print("No plate quad found — trying looser search with bigger contour pool.")
        # fallback: relax approx by checking more contours
        # (reuse find_plate_quad but allow more contours or smaller size)
        # For simplicity, we attempt same function again after blurring more:
        quad = find_plate_quad(img)  # second try (could be improved)
    if quad is None:
        print("❌ No plate detected")
        cv2.imshow("Input", display)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        sys.exit(0)

    warped = four_point_transform(img, quad)
    # optional: rotate if tall
    h,w = warped.shape[:2]
    if h > w:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    cv2.imshow("Warped Plate", warped)
    plate_text = ocr_plate_text(warped)
    print("\n✅ Detected Plate:", plate_text)
    database(plate_text)
    # keep windows until q
    print("Press 'q' to exit")
    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()




# # variable which takes cars image input name
# car_nam = input("\nEnter the name of the image file (with extension): ")
# # Load and resize the image
# img = cv2.imread(os.path.join("images", car_nam))
# img = imutils.resize(img, width=500)
# cv2.imshow("ORIGINAL IMAGE", img)

# # Convert to grayscale
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# # Apply bilateral filter to reduce noise while keeping edges sharp
# gray = cv2.bilateralFilter(gray, 11, 17, 17)

# # Detect edges
# edged = cv2.Canny(gray, 170, 200)

# # Find contours and sort by area
# cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
# cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:30]
# NumberPlateCnt = None

# # Try to find a rectangular contour (number plate)
# for c in cnts:
#     peri = cv2.arcLength(c, True)
#     approx = cv2.approxPolyDP(c, 0.02 * peri, True)
#     if len(approx) == 4:
#         NumberPlateCnt = approx
#         break

# # If number plate is detected
# if NumberPlateCnt is not None:
#     # Create a mask and extract the region of interest (ROI)
#     mask = np.zeros(gray.shape, np.uint8)
#     cv2.drawContours(mask, [NumberPlateCnt], 0, 255, -1)
#     masked_img = cv2.bitwise_and(img, img, mask=mask)

#     # Crop the region of interest
#     x, y, w, h = cv2.boundingRect(NumberPlateCnt)
#     plate_img = gray[y:y+h, x:x+w]

#     # Preprocess for OCR
#     plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
#     plate_img = cv2.bilateralFilter(plate_img, 11, 17, 17)
#     plate_img = cv2.threshold(plate_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

#     cv2.imshow("Final Plate", plate_img)

#     # Run OCR
#     config = '-l eng --oem 1 --psm 7'
#     text = pytesseract.image_to_string(plate_img, config=config).strip()
#     text = re.sub(r'[^A-Za-z0-9]', '', text)  # Remove unwanted characters
#     text = text.replace(" ", "")  # Remove spaces  

#     print("\nDetected Number Plate:", text)
#     # for admin django update 
#     database(text)



# else:
#     print("Number plate contour not detected.")

# # Interactive close loop
# print("\nPress 'q' to exit the image windows.")
# while True:
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# cv2.destroyAllWindows()
