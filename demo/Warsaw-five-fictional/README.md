# QueueLab Warsaw · five synthetic studies

Extract the entire ZIP into a new directory. Open [index.html](index.html) in a browser with local JavaScript enabled. The [presenter guide](walkthrough.html) is readable without JavaScript. Keep both HTML files and the local script together. Use the link below the title to move between the exercise and the notes.

1. In **Order detail**, move the quantity from 50 to 51 and watch the original-price label flip. Toggle the reset and check paired coverage.
2. In **Fragility**, change the left constant forecast and inspect the four rows.
3. In **Feed delay**, mark the delayed observation missing. Both arms drop the same key.
4. In **Masked learning**, edit one seed and see its effect on the average of the paired losses.
5. In **Transfer**, reverse the two probabilities and inspect the source-only comparison.

Keyboard controls use Tab, radio-group arrow keys, range arrows, Space for checkboxes and Enter for disclosures and links. Restore example resets the selected exercise. The scores use left loss minus right loss, equally weighted by date. In the delay case a positive difference means harm.

All orders, probabilities and outcomes are invented. These exercises compute example arithmetic and do not estimate any model performance. No installation, account, network, or server is required. If a managed browser restricts local JavaScript, the static walkthrough still contains the worked arithmetic. The example has two dates and cannot establish precision, generalization or exchange continuity.

## Integrity check

SHA256SUMS.txt contains SHA-256 values for the other four extracted files. From the extracted folder, PowerShell users can compare the file names and digests with this command.

```powershell
Get-FileHash -Algorithm SHA256 index.html,example.js,walkthrough.html,README.md
```

The ZIP's digest is supplied alongside the archive. Recalculate it independently before extraction. A checksum verifies a byte match to the reference, and does not authenticate the author.
