from fpdf import FPDF

pdf = FPDF()
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=15)

# Title
pdf.set_font("Helvetica", "B", 16)
pdf.cell(0, 12, "PA4 - TensorFlow Regression Report", new_x="LMARGIN", new_y="NEXT", align="C")
pdf.ln(4)

# ── Polynomial Regression ──
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 10, "Part 1: Polynomial Regression", new_x="LMARGIN", new_y="NEXT")

pdf.set_font("Helvetica", "B", 11)
pdf.cell(0, 8, "What features did you use?", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 7,
    "The feature used is 'bmi' (feature index 2 from the diabetes dataset). "
    "Two derived features were constructed: x (bmi) and x^2 (bmi squared), "
    "giving a polynomial model of the form y = a*x^2 + b*x + c.")
pdf.ln(2)

pdf.set_font("Helvetica", "B", 11)
pdf.cell(0, 8, "What are the learned weights and bias?", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 7,
    "After 1000 training steps with learning rate 0.1:\n"
    "  - Weight for x   (b): 345.5507\n"
    "  - Weight for x^2 (a): 10.6479\n"
    "  - Bias           (c): 152.1095\n\n"
    "Model: y = 10.6479*x^2 + 345.5507*x + 152.1095\n"
    "Final training loss: 4715.3848")
pdf.ln(6)

# ── Multivariate Regression ──
pdf.set_font("Helvetica", "B", 13)
pdf.cell(0, 10, "Part 2: Multivariate Regression", new_x="LMARGIN", new_y="NEXT")

pdf.set_font("Helvetica", "B", 11)
pdf.cell(0, 8, "What are the learned weights and bias?", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 7,
    "After 1000 training steps with learning rate 0.1, using all 10 features:\n"
    "  - W[0] ( age):  48.2466\n"
    "  - W[1] ( sex): -32.9273\n"
    "  - W[2] ( bmi): 258.9303\n"
    "  - W[3] (  bp): 180.8120\n"
    "  - W[4] (  s1):  36.2295\n"
    "  - W[5] (  s2):  10.7313\n"
    "  - W[6] (  s3):-148.3133\n"
    "  - W[7] (  s4): 133.8961\n"
    "  - W[8] (  s5): 229.5326\n"
    "  - W[9] (  s6): 128.5596\n"
    "  - Bias:        152.1335\n\n"
    "Final training loss: 3408.9612")
pdf.ln(2)

pdf.set_font("Helvetica", "B", 11)
pdf.cell(0, 8, "Which feature has the largest weight?", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", "", 11)
pdf.multi_cell(0, 7,
    "The feature with the largest weight (by absolute value) is 'bmi' "
    "with W = 258.9303.")

pdf.output("/Users/pranavelavarthi/Desktop/CS4740/PA4/pa4_report.pdf")
print("Report saved to pa4_report.pdf")
