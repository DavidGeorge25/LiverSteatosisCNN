**Figure 6. A pathologist can correct the training labels and inspect whole-slide fat maps in a web browser, with no software to install.**

**a**, The web application and how it connects to the analysis. One page is for correcting labels and one is for viewing whole slides. Each is run by a small Python server or exported as static files for an ordinary web host. The static review page was used in this study: one pathologist reviewed 70 fields in round 1 and 40 in round 2, and sent back the saved files. The corrected labels were used to train the next U-Net.

**b**, The review page, showing a training field from round 1 (254 µm wide) with the pathologist's corrections. Yellow, fat; red, vessel; dashed, not fat according to the program and left unchanged; white dots, outlines the pathologist gave a class. Of the 92 outlines, the pathologist set 62 to fat that the program had not called fat, marked 7 as vessel and confirmed 8 as fat.

**c**, The label of the same field before and after correction. Percentages are the fat area of the whole field. The lower 86% of the field is shown.

**d**, The slide page, showing the NASH-diet slide of Figure 4**a**. Left, the whole section with the fat found by the final U-Net in @COLOR@. Right, two of the side panels: fat area as % of tissue (@TILES@ fields, @MM2@ mm² of tissue) and where the fat is. Black box, field shown in **e**.

**e**, The field marked in **d**, with the fat overlay on (left) and off (right). This U-Net was not trained on slides from this staining batch.

Parts of the pages are cropped. Scale bars, 50 µm (**c**, **e**) and 2 mm (**d**).
