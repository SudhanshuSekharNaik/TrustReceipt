| # | Set | Receipt | Field | Said | Label | Confidence | Cause |
|---|---|---|---|---|---|---|---|
| 1 | clean | 37 | total | 20.000 | blank | 0.996 | **label missing**: TOTAL 20.000 is printed |
| 2 | clean | 27 | cash | blank | 61600 | 0.991 | **label choice**: "CHARGE5 61,600" is labelled as cash |
| 3 | clean | 95 | change | 201 | blank | 0.981 | **label missing**: KEMBALI 201 is printed |
| 4 | clean | 99 | tax | 6,818 | 0 | 0.978 | **label choice**: label takes the 0% tax line, not the 10% line |
| 5 | clean | 18 | subtotal | 156000 | blank | 0.975 | **label missing**: Sub Total 156000 is printed |
| 6 | clean | 76 | cash | blank | 110000 | 0.974 | **wrong line used**: the CASH amount was given as total, so cash was left blank |
| 7 | clean | 71 | subtotal | 198000 | blank | 0.948 | **label missing**: Sub Total 198000 is printed |
| 8 | clean | 66 | tax | 10.000Z | 3636 | 0.817 | **wrong line used**: read the rate 10.000% instead of the amount 3,636 |
| 9 | clean | 76 | total | *110000 | blank | 0.801 | **wrong line used**: took the CASH amount as total |
| 10 | clean | 39 | total | 3.112.800 | blank | 0.737 | **wrong line used**: took the credit card payment as total |
| 11 | clean | 59 | tax | 61,049 | 61849 | 0.733 | **digit misread**: 61,849 read as 61,049 |
| 12 | clean | 91 | tax | 6.000 | blank | 0.580 | **wrong line used**: took an item price as tax |
| 13 | clean | 4 | change | 28,400 | 25400 | 0.535 | **digit misread**: 25,400 read as 28,400 |
| 14 | clean | 49 | total | blank | 23000 | 0.510 | **amount missed**: "DUE 23,000" not taken as total |
| 15 | clean | 12 | change | blank | 0 | 0.489 | **amount missed**: "Total Kembalian 0" is printed |
| 16 | clean | 57 | total | 42.000 | blank | 0.423 | **wrong line used**: took the CASH amount as total |
| 17 | clean | 40 | total | 48.000 | 68000 | 0.328 | **digit misread**: 68,000 read as 48,000 |
| 18 | clean | 96 | tax | 0 | blank | 0.202 | **tax invented**: no tax line is printed |
| 19 | clean | 78 | subtotal | 30.000 | blank | 0.202 | **wrong line used**: copied the total into subtotal |
| 20 | clean | 33 | tax | 11,070 | 19557 | 0.180 | **wrong line used**: took the service charge as tax |
