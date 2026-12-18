import csv
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

rows = list(csv.reader(open("review_sheet.csv", encoding="utf-8-sig")))
wb = Workbook(); ws = wb.active; ws.title = "Review"
ws.append(["#", "Sentence", "Detected Russian words", "Is it mixing?", "Transcript OK?", "Notes", "dataset", "score", "row_id"])
for r in rows[1:]:
    ws.append([int(r[0]), r[1], r[2], "", "", "", r[6], int(r[7]), r[8]])

hdr = PatternFill("solid", fgColor="1F4E78")
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF"); c.fill = hdr
    c.alignment = Alignment(wrap_text=True, vertical="center")
fill_in = PatternFill("solid", fgColor="FFF2CC")
for row in ws.iter_rows(min_row=2):
    for c in row:
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in row[3:6]:
        c.fill = fill_in
for col, w in zip("ABCDEFGHI", [5, 80, 22, 16, 15, 25, 10, 7, 10]):
    ws.column_dimensions[col].width = w
ws.freeze_panes = "B2"

dv1 = DataValidation(type="list", formula1='"Y,R,B,N"', allow_blank=True,
                     promptTitle="Is it mixing?",
                     prompt="Y = Uzbek + Russian mixed\nR = all Russian\nB = only normal loanwords\nN = no Russian")
dv2 = DataValidation(type="list", formula1='"Y,N"', allow_blank=True,
                     promptTitle="Transcript OK?", prompt="Y = reads like real speech\nN = transcript looks broken")
ws.add_data_validation(dv1); ws.add_data_validation(dv2)
dv1.add(f"D2:D{ws.max_row}"); dv2.add(f"E2:E{ws.max_row}")

g = wb.create_sheet("How to fill")
for line in [
    "How to fill in (about 30-45 min)",
    "",
    "Fill only the yellow columns on the 'Review' sheet. Click a cell to get a dropdown.",
    "",
    "Is it mixing?",
    "  Y = Uzbek and Russian are mixed in the sentence   e.g. 'men Appleni zo'r deyman i mogu obosnovat pochemu'",
    "  R = the whole sentence is Russian (no Uzbek)",
    "  B = only normal loanwords Uzbeks always use (mashina, kvartira, telefon) - not real switching",
    "  N = no Russian at all (false alarm)",
    "",
    "Transcript OK?",
    "  Y = reads like something a person would say",
    "  N = transcription looks broken or garbled",
    "",
    "Notes: optional, anything interesting.",
    "Save the file when done.",
]:
    g.append([line])
g.column_dimensions["A"].width = 110
g["A1"].font = Font(bold=True, size=14)
wb.move_sheet("How to fill", offset=-1)
wb.active = 1
wb.save("review_sheet.xlsx")
print("saved", ws.max_row - 1, "rows")
