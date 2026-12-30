# Phase 1: what the CORD train split looks like

800 train receipts, dataset revision `7f0115a4`. Test was not opened.

## Missing fields

| Field | Present | Missing | Missing % |
|---|---|---|---|
| subtotal | 530 | 270 | 33.8% |
| tax | 352 | 448 | 56.0% |
| total | 779 | 21 | 2.6% |
| cash | 517 | 283 | 35.4% |
| change | 500 | 300 | 37.5% |

**Conclusion:** A third of the answers should be blank, and tax is missing on 56% of receipts. The system must be able to say "not printed" and score that answer too.

## Do the labels add up?

| Sum | Answer | Receipts |
|---|---|---|
| bill | adds up | 369 |
| bill | untestable | 278 |
| bill | adds up with service | 80 |
| bill | does not add up | 57 |
| bill | adds up with several | 8 |
| bill | adds up with discount | 8 |
| payment | adds up | 418 |
| payment | untestable | 368 |
| payment | does not add up | 14 |

We put 3521 wrong totals into the bill sum. Accepting any printed amount as the gap passed 9.1% of them. Requiring a labelled charge passed 0.4%.

**Conclusion:** Of the bills that can be tested, 89% add up, but many only after a service charge or discount. Arithmetic is a useful check if it allows named charges only. Accepting any printed amount as the gap would let 9.1% of wrong totals through.

## Label problems (leads to check by eye)

- Blank label, but a row with that name has an amount: 25 cases, {'cash': 13, 'subtotal': 4, 'tax': 1, 'change': 1, 'total': 6}
- Field given more than once, last one scored: {'subtotal': 8, 'total': 1, 'tax': 5, 'cash': 6, 'change': 1}
- Values that lose a two-digit ending in the official code: 137
- Labelled value not among the printed amounts: {'subtotal': 0, 'tax': 2, 'total': 0, 'cash': 0, 'change': 0}

| Receipt | Field | Printed row | Labelled as |
|---|---|---|---|
| 132 | cash | TOTAL BAYAR 117,999.00 | total.creditcardprice |
| 137 | cash | TOTAL BAYAR 88,000.00 | total.creditcardprice |
| 182 | cash | T-CASH DISC 4,500 | total.total_etc |
| 182 | cash | T-CASH 18,000 | total.emoneyprice |
| 216 | cash | T-CASH 23.000 | total.emoneyprice |
| 241 | cash | Sisa Bayar 500 | total.changeprice |
| 250 | subtotal | Sub Total 15000 | total.total_price |
| 259 | subtotal | Sub Total 15000 | total.total_price |
| 264 | cash | 1 PORK TENDER (L) 72,000 | menu.cnt, menu.nm, menu.price |
| 290 | tax | Pajak Resto 9,818 | sub_total.discount_price |
| 398 | change | CHANGE TO CHICKEN BOX 909 | menu.nm, menu.price |
| 473 | cash | TOTAL BAYAR. 31,900 | total.total_price |
| 490 | total | Total Rp. 250.000 | menu.price |
| 490 | cash | Tunai Rp. 250.000 | total.changeprice |
| 500 | total | TOTAL 63,636 | sub_total.subtotal_price |
| 500 | total | GRAND TOTAL 70,000 | total.total_etc |
| 576 | cash | T-CASH 23.000 | total.emoneyprice |
| 583 | subtotal | SUB-TOTAL 72,500.00 | total.total_price |
| 670 | total | Total Rp. 200.000 | menu.price |
| 685 | cash | T-CASH 29,500 | total.emoneyprice |

**Conclusion:** Some labels are incomplete, for example receipt 490, where the total is printed but labelled as something else. A few errors are therefore not the fault of the model. Labels are still scored as published.

## Split

69 look-alike pairs, largest group 4. Each group stays in one part.

| Part | Receipts | subtotal missing | tax missing | total missing | cash missing | change missing |
|---|---|---|---|---|---|---|
| R | 200 | 36% | 60% | 3% | 34% | 36% |
| C1 | 300 | 32% | 53% | 2% | 34% | 37% |
| C2 | 300 | 34% | 56% | 3% | 37% | 39% |

## Names printed beside each field, part R

| CORD category | Names |
|---|---|
| sub_total.subtotal_price | SUBTOTAL (51), SUB TOTAL (29), SUBTOTAL: (11), TOTAL (10), ITEMS: (4), SUBTTL (3), SUB-TOTAL (3), ITEM: SUBTOTAL (2), NET SALES (2), HARGA JUAL (2), DASAR PENGENAAN PAJAK (2), SUB. TOTAL (2), ITEMS :4 (1), QTY: SUBTOTAL (1), TOTAL ITEM (1) |
| sub_total.tax_price | TAX (32), PB1 (11), P.REST (5), PB1: (5), PB (4), RESTAURANT TAX (3), VAT (2), PPN= (2), PAJAK (2), F.REST (1), SUBTOTAL (1), PAIRK 10% (1), TAX TOTAL (1), PB1-TAX TAX (1), PAJAK SERVI SUBTOTAL REST CHARGE (1) |
| total.total_price | TOTAL (108), GRAND TOTAL (25), TOTAL. (14), TOTAL: (12), TL (5), DU (3), SUB TOTAL (3), ***TOTAL (2), GRANDTOTAL (2), GRAND (2), DINE IN TOTAL (2), ROUNDING (1), PCS DUE (1), AMOUNT DUE (1), TOTAL RUPIAH (1) |
| total.cashprice | CASH (89), TUNAI (19), TENDERED: (7), CASHIDR (5), CASH IDR (4), BAYAR (3), TENDERED (2), PAY CASH CHANGE : (2), CASH: (1), ~CASH (1), BALANCE (1), BFWD (1), USTOMER PAID CASH: (1), ~ CASH (1), PAY CASH CHANGE: (1) |
| total.changeprice | CHANGE (51), KEMBALI (23), CHANGE DUE (12), CHANGE: (11), CHANGED (10), KEMBALIAN (9), CHANGEDUE (2), CG (2), PAY CASH CHANGE : (2), DUE (1), USTOMER CHANGE: (1), <EMBALI (1), PAY CASH CHANGE: (1), CASH CHANGE (1) |
| sub_total.service_price | SERVICE CHARGE (8), SERVICE (5), SERVICES (2), SC (2), SERV. CHARGE (1), SVC CHG (1), PAJAK SERVI SUBTOTAL REST CHARGE (1), SERVICE CH (1) |
| sub_total.othersvc_price | none |
| sub_total.discount_price | DISCOUNT (7), SPECIAL DISC (1), DISCOUNT TOTAL (1), DISCOUNT (0%) (1), PB (1), DISC (1), DISC. (1), DISC MANDIRI (1) |
| total.creditcardprice | DEBET CARD (3), DEBIT CARD: (3), DEBIT BCA: (2), TOTAL BAYAR (2), CARD (2), TOTAL. (1), MEGA OFFLINE EFT: (1), MFGA OFFLINE EFT: (1), BCA CARD (1), KARTU (1), DEBITBCA2704 (1), BCA CARD. (1), VISA (M) (1), VISA BCA: (1), VISA (1) |
| total.emoneyprice | GOPAY (4), GO-PAY STATIC QR (3), FLAZZ (2), OTHER (2), E-MONEY (2), FLASH BCA: (1), OVO (1), GORESTO (1), LAZZ 7641 (1) |
