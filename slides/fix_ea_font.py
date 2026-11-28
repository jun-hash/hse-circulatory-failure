"""Korean deck post-process: theme 동아시아(ea) 글꼴이 비어 있으면 한글이 대체 글꼴로 깨진다.
theme의 major/minor ea 글꼴을 지정하고, 텍스트 run의 lang을 ko-KR로 바꾼다."""
import re, shutil, sys, tempfile, zipfile

src, font = sys.argv[1], sys.argv[2]
tmp = tempfile.mktemp(suffix=".pptx")
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        if item.filename.startswith("ppt/theme/") and item.filename.endswith(".xml"):
            data = data.decode("utf-8").replace('<a:ea typeface=""/>', f'<a:ea typeface="{font}"/>').encode("utf-8")
        elif re.match(r"ppt/(slides|slideLayouts|slideMasters)/.*\.xml$", item.filename):
            data = data.decode("utf-8").replace('lang="en-US"', 'lang="ko-KR" altLang="en-US"').encode("utf-8")
        zout.writestr(item, data)
shutil.move(tmp, src)
print("patched", src)
