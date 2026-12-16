# Used by setup.ps1 and start.ps1: the newest installed Rscript.exe
function Find-Rscript {
    $onPath = Get-Command Rscript -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    $found = Get-ChildItem "$env:ProgramFiles\R\R-*\bin\Rscript.exe" -ErrorAction SilentlyContinue |
        Sort-Object { [version]($_.FullName -replace '^.*\\R-([0-9.]+).*$', '$1') } | Select-Object -Last 1
    if (-not $found) { throw 'R was not found. Install R 4.6 from cran.r-project.org.' }
    return $found.FullName
}
