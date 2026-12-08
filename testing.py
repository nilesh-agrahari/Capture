import cv2
import easyocr
import numpy as np
import re

# Load EasyOCR (English)
reader = easyocr.Reader(['en'], gpu=False)

# COMMON OCR MISTAKES (mapping table)
CORRECTIONS = {
    "O": "0", "D": "0",
    "I": "1", "L": "1", "T": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "G": "6",
}

def cleanup(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9]", "", text)

    fixed = ""
    for i, ch in enumerate(text):
        if ch in CORRECTIONS:
            fixed += CORRECTIONS[ch]
        else:
            fixed += ch
    return fixed


def format_indian_plate(text):
    """
    Try to enforce Indian plate pattern:
    [AA][NN][A][NNNN]
    Example:
    MH12DE1433
    HR29J1157
    RJ14CV0002
    21BH2345AA
    """

    if len(text) < 8:
        return text  # too short, skip

    # try splitting by Indian-like pattern
    match = re.match(r"([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{3,4}[A-Z]*)", text)
    if match:
        g = match.groups()
        return "".join(g)

    return text


def detect_plate(img):
    # Convert to grayscale and enhance
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(gray, 30, 200)

    cnts, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:20]

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / float(h)

            if 2.5 < aspect < 7:  # Indian plate ratio
                plate = img[y:y+h, x:x+w]
                return plate

    return None


def run_anpr(path):
    img = cv2.imread(path)
    if img is None:
        print("❌ File not found")
        return

    plate = detect_plate(img)

    if plate is None:
        print("❌ NO PLATE DETECTED — trying whole image OCR...")
        plate = img

    # OCR
    result = reader.readtext(plate, detail=0)
    if not result:
        print("❌ OCR failed")
        return

    text = cleanup(result[0])
    text = format_indian_plate(text)

    print("\n✅ FINAL NUMBER PLATE:", text)

    cv2.imshow("Plate", plate)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ------------------------
# RUN
# ------------------------
filename = input("Enter image file name: ")
run_anpr("images/" + filename)
