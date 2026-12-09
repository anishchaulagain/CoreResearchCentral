"""Turn the blind annotation CSVs into Excel workbooks with guidelines, wrapped text and a yes/no dropdown.
usage: python make_sheets.py   (from this folder)"""
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

GUIDE = [
    "TASK: for each pair, decide whether résumé A and résumé B are the SAME RÉSUMÉ (one document in two versions).",
    "",
    "Answer YES when both describe the same person's same CV, even if:",
    "  - formatting, spacing, capitalisation or section order differ;",
    "  - a few words, a line, a date or a job-title line were added, removed or edited;",
    "  - one is a shortened or slightly extended version of the other.",
    "Answer NO when they are different people's résumés, even if:",
    "  - they use the same template or the same section headings;",
    "  - they share standard phrases, skills lists or boilerplate;",
    "  - they are for the same occupation.",
    "Clues: the same employers, dates, degrees, projects and distinctive sentences point to YES;",
    "different employers, dates or career histories point to NO.",
    "",
    "RULES",
    "  - Work alone. Do not discuss pairs with the other annotator until both of you have finished.",
    "  - Fill every row of column D with yes or no (dropdown). Use column E for notes if a case was hard.",
    "  - Do not open the folder _key_do_not_open_before_labelling until you have finished.",
    "  - These texts contain real personal data. Keep the file private; do not upload or share it.",
    "",
    "Expected time: about 1 to 2 hours for 200 pairs.",
]

for who in ("annotator1", "annotator2"):
    d = pd.read_csv(f"E16a_sheet_{who}.csv")
    wb = Workbook(); g = wb.active; g.title = "Guidelines"
    for i, line in enumerate(GUIDE, 1):
        c = g.cell(row=i, column=1, value=line); c.font = Font(bold=line.isupper() or line.startswith("TASK"))
    g.column_dimensions["A"].width = 120
    ws = wb.create_sheet("Pairs")
    head = ["pair_id", "resume_A", "resume_B", "same_resume (yes/no)", "notes"]
    ws.append(head)
    for c in ws[1]: c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="2C4F86")
    for r in d.itertuples(index=False):
        ws.append([r.pair_id, str(r.resume_A)[:32000], str(r.resume_B)[:32000], "", ""])
    for col, w in zip("ABCDE", (9, 80, 80, 14, 30)): ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row: c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[row[0].row].height = 300
    dv = DataValidation(type="list", formula1='"yes,no"', allow_blank=True); ws.add_data_validation(dv); dv.add(f"D2:D{len(d) + 1}")
    ws.freeze_panes = "B2"
    wb.save(f"E16a_pairs_{who}.xlsx"); print("written", f"E16a_pairs_{who}.xlsx", len(d), "pairs")
