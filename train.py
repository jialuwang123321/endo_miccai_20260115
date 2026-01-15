from __future__ import absolute_import, division, print_function

from options import LiteMonoOptions
from trainer import Trainer
import ipdb as pdb
options = LiteMonoOptions()
opts = options.parse()

print(f"Parsed model type: {opts.model}")

# pdb.set_trace()

if __name__ == "__main__":
    trainer = Trainer(opts)
    trainer.train()
