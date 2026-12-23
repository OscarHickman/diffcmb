#!/bin/bash
# Crop a regenerated paper PDF the way the committed paper PDFs are cropped (1cbe604, 049cea9).
# Usage: bash scripts/paper/crop_like_committed.sh IN.pdf OUT.pdf COMMITTED_REF.pdf
# Box = ghostscript bbox +/- 0.72 pt. If the committed CropBox starts at x = 0 (subpanel rows), keep the full
# page width and widen y to the union with the committed y range. Rewrites losslessly (Flate, no downsampling).
in=$1; out=$2; ref=$3
read x0 y0 x1 y1 < <(gs -q -dBATCH -dNOPAUSE -sDEVICE=bbox "$in" 2>&1 | awk '/HiRes/{print $2,$3,$4,$5}')
read mx0 my0 mx1 my1 < <(grep -a -o '/MediaBox \[[^]]*\]' "$in" | head -1 | tr -d '[]/MediaBox' )
read rx0 ry0 rx1 ry1 < <(grep -a -o '/CropBox \[[^]]*\]' "$ref" | head -1 | tr -d '[]/CropBox')
box=$(awk -v a=$x0 -v b=$y0 -v c=$x1 -v d=$y1 -v w=$mx1 -v r=$rx0 -v q0=$ry0 -v q1=$ry1 'BEGIN{a-=0.72;b-=0.72;c+=0.72;d+=0.72; if (r+0==0){a=0;c=w; if (q0<b) b=q0; if (q1>d) d=q1}; printf "%.2f %.2f %.2f %.2f",a,b,c,d}')
gs -q -dBATCH -dNOPAUSE -dSAFER -sDEVICE=pdfwrite -dCompatibilityLevel=1.5 -dAutoRotatePages=/None \
  -dAutoFilterColorImages=false -dAutoFilterGrayImages=false -dColorImageFilter=/FlateEncode \
  -dGrayImageFilter=/FlateEncode -dDownsampleColorImages=false -dDownsampleGrayImages=false \
  -dDownsampleMonoImages=false -dPassThroughJPEGImages=true -o "$out" -c "[/CropBox [$box] /PAGES pdfmark" -f "$in"
echo "$(basename $out) [$box]"
