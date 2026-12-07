"""The registry of expected-output renderers for the homework notebooks.

WHY: every homework question that shows a table or a chart has an "Expected output" image in assets/.
The image is made by running the SOLUTION of that question, so it is always the same as what a correct answer
prints. The solutions live in the modules listed below, never in a notebook.

How it works:
  - A module in this folder defines RENDERERS, a dict {image stem: function}. The function takes no argument
    and returns a matplotlib Figure. The stem is the file name without "_expected.png", for example "hw01_q1a",
    so the image is assets/hw01_q1a_expected.png.
  - scripts/make_expected_outputs.py imports every module named in MODULES and renders them all.

To add a module, add its name to MODULES (one line) and nothing else. The stems of different modules must not
clash; the script stops with a message if two do.
"""

MODULES = (
    "hw_a",
    "hw_b",
)
