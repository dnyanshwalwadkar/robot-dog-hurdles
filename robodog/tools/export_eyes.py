"""Pack the object detector for the browser demo: docs/brains/eyes.js, 16-bit numbers.

python -m robodog.tools.export_eyes"""

import base64
import json

import numpy as np

from robodog.vision.detector import load

b64 = lambda a: base64.b64encode(np.asarray(a, np.float16).tobytes()).decode()


def main(out="docs/brains/eyes.js"):
    net, L = load(), []
    for block in net.body:  # fold every normalisation layer into the convolution before it
        c, n = block[0], block[1]
        k = (n.weight / (n.running_var + n.eps).sqrt()).detach()
        L.append(
            dict(
                i=c.in_channels,
                o=c.out_channels,
                k=3,
                s=c.stride[0],
                w=b64((c.weight * k[:, None, None, None]).detach().numpy()),
                b=b64((n.bias - n.running_mean * k).detach().numpy()),
            )
        )
    h = net.head
    L.append(
        dict(
            i=h.in_channels,
            o=h.out_channels,
            k=1,
            s=1,
            w=b64(h.weight.detach().numpy()),
            b=b64(h.bias.detach().numpy()),
        )
    )
    open(out, "w").write("export default " + json.dumps(L) + "\n")
    print(out)


if __name__ == "__main__":
    main()
