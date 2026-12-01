# Render the editable source deck with desktop PowerPoint on Windows.
[CmdletBinding()]
param([string]$OutputDirectory = $PSScriptRoot)

$ErrorActionPreference = 'Stop'
$deckPath = Join-Path $PSScriptRoot 'PorousFlow.pptx'
$destination = [IO.Path]::GetFullPath($OutputDirectory)
$slidesPath = Join-Path $destination 'slides'
New-Item -ItemType Directory -Path $slidesPath -Force | Out-Null
$app = New-Object -ComObject PowerPoint.Application
$deck = $null
try {
    $deck = $app.Presentations.Open($deckPath, $true, $false, $false)
    if ($deck.Slides.Count -ne 5) { throw "Expected five PorousFlow slides, including the research poster" }
    $deck.SaveAs((Join-Path $destination 'PorousFlow.pdf'), 32)
    foreach ($slide in $deck.Slides) {
        $file = Join-Path $slidesPath ("slide-" + $slide.SlideIndex + ".png")
        $slide.Export($file, 'PNG', 1920, 1080)
    }
} finally {
    if ($deck) { $deck.Close() }
    if ($app.Presentations.Count -eq 0) { $app.Quit() }
}
