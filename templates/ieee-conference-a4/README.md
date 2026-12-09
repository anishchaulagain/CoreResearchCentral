# IEEE conference template (A4, Word)

| File | Notes |
|---|---|
| `conference-template-a4.docx` | IEEE's original A4 conference template, unchanged. Word saves it in *Strict* Open XML, which `python-docx` cannot open. |
| `conference-template-a4-transitional.docx` | The same template re-saved by Word as a regular (*Transitional*) `.docx`. This is the file the paper builders (`python-docx`) take as their first argument. |

## Making the transitional copy again

Open the original in Word, choose **Save As → Word Document (*.docx)**, and save it under a new name. From PowerShell:

```powershell
$w = New-Object -ComObject Word.Application; $w.Visible = $false
$d = $w.Documents.Open("$PWD\conference-template-a4.docx")
$d.SaveAs([ref]"$PWD\conference-template-a4-transitional.docx", [ref]16)   # 16 = wdFormatDocumentDefault
$d.Close(); $w.Quit()
```

## How the builders use it

The builders open the template and take its styles:
- `paper title`, `Author`, `Abstract`, `Keywords`;
- `Heading 1`, `Heading 2`, `Heading 5`;
- `Body Text`, `bullet list`, `equation`, `figure caption`, `table head`, `references`.

They then delete the template's sample text and write the paper in its place. If a newer IEEE template renames any
of these styles, update the style names in the builder.

`heritage-image-colorization` works from the original instead. It unpacks the Strict file into a folder and edits
the XML directly; see that project's `paper/build/build.py`.
