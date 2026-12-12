# Team 101 – Final run checklist (Prayogshala VM)

## Files to upload to the VM (same folder)
| File | Needed by |
|---|---|
| `Team 101 - MAB.ipynb` | Part 1 |
| `fraudDataset.csv` | Part 1 |
| `Team 101 - DP.ipynb` | Part 2 |
| Inventory dataset from the DP Google Drive link (BITS email), as `.csv` or `.xlsx` | Part 2 |

The DP notebook finds the inventory file automatically: any CSV or Excel file in the folder that has the columns `Product`, `Quantity Ordered` and `Cost per Unit`. If that fails, set `DATASET_PATH = "<file name>"` in the Configuration cell. If the order date column isn't detected, set `DATE_COL = "<column name>"` in the same cell.

## Steps for each notebook
1. Open the notebook in the VM's Jupyter.
2. In the **first code cell**, paste the VM ID shown in the Prayogshala console or browser-tab title into `VM_ID_MANUAL = ""`.
3. Choose **Kernel → Restart Kernel and Run All Cells**. Expected run time: MAB about 30 s, DP about 15 s plus data loading.
4. Check that no cell shows an error and that every check prints ✔.
5. Take timestamped screenshots with the Prayogshala window title, the taskbar clock and the notebook visible:
   - the header cell output (timestamp + VM ID);
   - one screenshot per task section (MAB: Tasks 1–5; DP: data and configuration, Task 1 checks, VI, PI, heatmaps, simulation table, Task 4 table).
6. Export to PDF (File → Save and Export Notebook As → PDF/WebPDF, or Print → Save as PDF) and add the screenshots at the end.
7. Name the final files **`Team 101 - MAB.pdf`** and **`Team 101 - DP.pdf`**.

## After the DP run, re-read these against your real numbers
The DP discussion is written to hold for any dataset, but check these points against your actual outputs:
- §1.2: the printed counts of dropped rows and filled values.
- §4.3: the ordering patterns (stock-building in early months, the order-up-to boundary, lower orders in month 12).
- §5.2: the output of the 5× penalty cell. It reports whether the changed states are actually reached in the simulation, and the text covers both cases.

The MAB results are fully seeded, so the numbers quoted in the MAB text should match exactly on the VM. If your numpy version is very different and a number changes, update the matching sentence.

## Before submitting
- [ ] Both PDFs start with the timestamp and VM ID output.
- [ ] Screenshots included in both PDFs.
- [ ] File names: `Team 101 - MAB.pdf`, `Team 101 - DP.pdf`.
- [ ] Old versions (`_previous_version/`) are not submitted.
