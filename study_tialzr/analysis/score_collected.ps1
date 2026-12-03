# Local processing of the completed GRACE and DPA4 result downloads.
param([string]$PythonExe)
$ErrorActionPreference = 'Stop'
$study = Split-Path -Parent $PSScriptRoot
$project = Split-Path -Parent $study
if (-not $PythonExe) {
    $PythonExe = Join-Path (Split-Path -Parent $project) 'TiAl/testset/.venv/Scripts/python.exe'
}
$grace = Join-Path $study 'grace/results'
$dpaMain = Join-Path $study 'dpa4/collected/21035122/results'
$dpaProperties = Join-Path $study 'dpa4/collected/21035472'
$dpaGamma = Join-Path $study 'dpa4/collected/21035488'
$scores = Join-Path $study 'analysis/prediction_scores'
$gamma = Join-Path $study 'gamma_lattice/results/comparison.json'

& $PythonExe (Join-Path $PSScriptRoot 'score_predictions.py') --run GRACE $grace --run DPA4 $dpaMain --run DPA4 $dpaProperties --out $scores
if ($LASTEXITCODE -ne 0) { throw 'Frame scoring failed. Verify the result downloads.' }
$all = @(Import-Csv (Join-Path $scores 'scores.csv') | Where-Object { $_.group_type -eq 'cohort' -and $_.group -eq 'all' })
foreach ($f in @('GRACE', 'DPA4')) {
    foreach ($m in @('pretrained', 'finetuned')) {
        foreach ($s in @('train','validation','test','legacy_test')) {
            $match = @($all | Where-Object { $_.family -eq $f -and $_.model -eq $m -and $_.split -eq $s })
            if ($match.Count -ne 1) { throw "Missing completed predictions for $f/$m/$s." }
        }
    }
}
& $PythonExe (Join-Path $study 'gamma_lattice/score_gamma.py') --run GRACE_pretrained (Join-Path $grace 'gamma_results/pretrained-*.json') --run GRACE_finetuned (Join-Path $grace 'gamma_results/finetuned-*.json') --run DPA4_pretrained (Join-Path $dpaGamma 'pretrained-gamma.json') --run DPA4_finetuned (Join-Path $dpaGamma 'finetuned-gamma.json') --out $gamma
if ($LASTEXITCODE -ne 0) { throw 'Experimental gamma scoring failed. Verify the result downloads.' }
Write-Output "Frame metrics and paired changes: $scores"
Write-Output "Room-temperature gamma comparison: $gamma"
