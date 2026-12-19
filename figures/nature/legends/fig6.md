**Figure 6. A pathologist can correct the training labels and inspect whole-slide steatosis maps in a web browser, with no software to install.**

**a**, The web application and how it connects to the analysis. One page is for correcting labels and one is for viewing whole slides. Each is run by a small Python server or exported as static files for an ordinary web host. The static review page was used in this study: one pathologist reviewed 70 fields in round 1 and 40 in round 2, and sent back the saved files. Of these, 46 and 23 were corrections used to train the next U-Net, 36 were the held-out test fields and 5 were blind repeats.

**b**, The review page, showing a training field from round 1 (254 µm wide) with the pathologist's corrections. Yellow, fat droplet; red, vessel; dashed, not called steatosis by the program and left unchanged; white dots, outlines the pathologist gave a class. Of the 92 outlines, the pathologist set 62 that the program had not called to fat droplet, marked 7 as vessel and confirmed 8 as fat droplet.

**c**, The label of the same field before and after correction. Percentages are the steatosis area of the whole field. The lower 86% of the field is shown.

**d**, The slide page, showing the NASH-diet slide of Figure 4**a**. Left, the whole section with the steatosis found by the final U-Net in yellow. Right, two of the side panels: steatosis area as % of tissue (1,485 fields, 95.7 mm² of tissue) and its distribution over the section. Black box, field shown in **e**.

**e**, The field marked in **d**, with the steatosis overlay on (left) and off (right). This U-Net was not trained on slides from this staining batch.

Parts of the pages are cropped. Scale bars, 50 µm (**c**, **e**) and 2 mm (**d**).
