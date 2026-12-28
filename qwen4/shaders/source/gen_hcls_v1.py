# gen_hcls_v1.py (agent gemm, by obl1vn, GPL-3.0): H533 hcup variant source = hcup_v1/hcup.comp with its main() wrapped:
#   #ifdef VIOLA_NEW <hcls_new.glsl> #else <stock main> #endif  -> without defines the stock SPIR-V must come out byte-identical.
#   usage: gen_hcls_v1.py <hcup.comp> <hcls_new.glsl> <out.comp>
import sys
src, new, out = sys.argv[1:4]
s = open(src).read()
n = open(new).read()
a = 'void main() {'
if s.count(a) != 1:
    sys.exit('anchor count %d' % s.count(a))
i = s.index(a)
if not s.rstrip().endswith('}'):
    sys.exit('stock main does not end the file')
head, body = s[:i], s[i:]
if 'VIOLA_NEW' in s or 'shared float sg[32];' not in head:
    sys.exit('unexpected stock source')
o = head + '#ifdef VIOLA_NEW\n' + n.rstrip() + '\n#else\n' + body.rstrip() + '\n#endif\n'
open(out, 'w').write(o)
print('GEN hcls ok lines %d (stock %d new %d)' % (o.count('\n'), s.count('\n'), n.count('\n')))
