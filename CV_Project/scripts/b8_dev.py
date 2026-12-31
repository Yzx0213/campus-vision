"""Development study on the second half of the validation windows only."""
from b8_tracker import *
def post(minimum,quality,span,fill,repair,strength=.94):
    return dict(family='post',post=dict(minimum=minimum,quality=quality,span=span,strength=strength,fill=fill,repair=repair))
options={
    'main':choices['main'],'stable':choices['stable'],
    'pan':post(8,.35,7,10,20),'mid':post(8,.32,6,9,20),
    'short':post(5,.30,6,9,20),'wide':post(8,.35,9,14,24),
    'strict':post(10,.38,8,10,15),'strong':post(10,.395,10,12,20),
    'stronger':post(12,.395,11,14,22),
    'wide_soft':post(8,.32,10,14,25,.83),
    'simple':post(5,.0,9,10,18),'restore':post(8,.33,6,17,25,.88),
    'byte_tight':preset(family='byte',high=.59,low=.29,birth=.71,mem=30,minimum=8,span=7,strength=.92,fill=10,repair=15),
    'byte_mid':preset(family='byte',mix=.35,box=.6,high=.52,low=.19,birth=.62,mem=30,minimum=8,span=7,strength=.92,fill=9,repair=15),
    'byte_slow':preset(family='byte',mix=.2,box=.4,high=.46,low=.13,birth=.57,mem=30,minimum=8,span=7,strength=.92,fill=9,repair=15)}
if __name__=='__main__':screen('cal2',options)