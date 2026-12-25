| model | role class | init +½ | init −½ | mult +½ | mult −½ | lr +½ | lr −½ | eps +½ | eps −½ | wd +½ | wd −½ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt2 | position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false | DET(48) | DET(40) | DET(71) | DET(71) | DET(4) | DET(13) | UNPROT[underpowered] | — | — | — |
| gpt2 | position=hidden,side=none,fan_in=const,fan_out=s^1,vector=true | DET(67) | DET(63) | DET(78) | DET(69) | DET(8) | DET(4) | UNPROT[underpowered] | UNPROT[underpowered] | — | — |
| moe | position=hidden,side=in,fan_in=s^1,fan_out=const,vector=false | DET(1) | DET(1) | DET(2) | DET(2) | DET(1) | DET(1) | UNPROT[underpowered] | UNPROT[underpowered] | UNPROT[underpowered] | UNPROT[underpowered] |
| moe | position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false | DET(21) | DET(19) | refused | refused | DET(1) | DET(1) | UNPROT[underpowered] | UNPROT[underpowered] | UNPROT[underpowered] | UNPROT[underpowered] |
| moe | position=hidden,side=out,fan_in=s^1,fan_out=s^1,vector=false | DET(2) | DET(2) | refused | refused | DET(1) | DET(1) | UNPROT[underpowered] | UNPROT[underpowered] | UNPROT[underpowered] | UNPROT[underpowered] |
| moe | position=input,side=out,fan_in=const,fan_out=s^1,vector=false,input=one_hot | DET(32) | DET(29) | DET(38) | DET(34) | DET(3) | DET(3) | DET(2) | DET(2) | UNPROT[underpowered] | UNPROT[underpowered] |
| moe | position=output,side=in,fan_in=s^1,fan_out=const,vector=false | DET(9) | DET(9) | DET(12) | DET(14) | DET(1) | — | — | — | — | — |

unprotected plants: 17 of 60
- gpt2 position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false eps 1
- gpt2 position=hidden,side=none,fan_in=const,fan_out=s^1,vector=true eps 1
- gpt2 position=hidden,side=none,fan_in=const,fan_out=s^1,vector=true eps -1
- moe position=hidden,side=in,fan_in=s^1,fan_out=const,vector=false eps 1
- moe position=hidden,side=in,fan_in=s^1,fan_out=const,vector=false eps -1
- moe position=hidden,side=in,fan_in=s^1,fan_out=const,vector=false weight_decay 1
- moe position=hidden,side=in,fan_in=s^1,fan_out=const,vector=false weight_decay -1
- moe position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false eps 1
- moe position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false eps -1
- moe position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false weight_decay 1
- moe position=hidden,side=in,fan_in=s^1,fan_out=s^1,vector=false weight_decay -1
- moe position=hidden,side=out,fan_in=s^1,fan_out=s^1,vector=false eps 1
- moe position=hidden,side=out,fan_in=s^1,fan_out=s^1,vector=false eps -1
- moe position=hidden,side=out,fan_in=s^1,fan_out=s^1,vector=false weight_decay 1
- moe position=hidden,side=out,fan_in=s^1,fan_out=s^1,vector=false weight_decay -1
- moe position=input,side=out,fan_in=const,fan_out=s^1,vector=false,input=one_hot weight_decay 1
- moe position=input,side=out,fan_in=const,fan_out=s^1,vector=false,input=one_hot weight_decay -1
