# Labeling-guide: dansk kundeservice-triage

Guiden bruges af mennesker i labeling-værktøjet og indsættes ordret i prompts til Claude, så
alle labels følger de samme regler. Ret reglerne her, ikke i koden.

## kategori (præcis én)

| Kategori | Brug når kundens hovedanliggende er … |
|---|---|
| `faktura` | en regning, betaling, opkrævning, dobbelt træk, rykker, kreditnota, prisændring på en faktura |
| `levering` | en forsendelse: forsinket, ikke modtaget, forkert adresse, track & trace, afhentning, ændring af levering |
| `reklamation` | en vare eller ydelse er defekt, beskadiget, forkert eller ikke som lovet; ønske om ombytning, returnering eller pengene tilbage |
| `opsigelse` | at opsige, nedgradere, sætte på pause eller fortryde et abonnement, en aftale eller et medlemskab |
| `teknisk` | noget, der ikke virker: login, app, hjemmeside, forbindelse, opsætning af et produkt, fejlbeskeder |
| `andet` | alt andet: generelle spørgsmål, ros, adresseændring, GDPR-anmodning, spam, uklare henvendelser |

Regler:
- Rummer mailen flere emner, vælges det emne, kunden **beder om handling på** først eller tydeligst. Er de lige vigtige, vælges det, der står først.
- Fortrydelsesret på et køb (returnere en vare, der ikke fejler noget) er `reklamation`. Fortrydelse af et abonnement er `opsigelse`.
- En faktura for et abonnement, kunden mener allerede er opsagt, er `faktura`, hvis kunden klager over beløbet, og `opsigelse`, hvis kunden beder om at få opsigelsen gennemført.

## hastighed

| Værdi | Brug når … |
|---|---|
| `høj` | der er økonomisk tab eller tab af en vigtig ydelse nu (ingen strøm/internet, dobbelt træk, inkasso), en klar deadline inden for få dage, trussel om at gå til Forbrugerklagenævnet/advokat/presse, eller sikkerhed og persondata (hacket konto, læk) |
| `normal` | en almindelig sag, der skal løses, men uden akut tab eller kort deadline |
| `lav` | et spørgsmål, ros, ønske til fremtiden eller noget, der kan vente |

Vurdér sagen, ikke tonen: en vred kunde med et lavpraktisk spørgsmål er `normal`, en høflig kunde uden internet i en uge er `høj`.

## felter

Udfyld kun det, der står **eksplicit** i mailen. Gæt aldrig. Mangler et felt, er det `null`.

- `ordrenummer`: som skrevet, uden `#` og uden ordet "ordre". Bevar bogstaver, bindestreger og foranstillede nuller (`DK-004512`).
- `kundenummer`: som skrevet. Medlemsnummer, abonnementsnummer og kundenr. tæller som kundenummer. Telefonnumre og CPR-numre er **ikke** kundenumre.
- `beløb`: det beløb, sagen handler om, som tal med punktum som decimaltegn (`1.299,50 kr.` → `1299.5`). Nævnes flere, vælges det omtvistede eller det, kunden vil have refunderet. Valuta angives ikke.
- `dato`: den dato, sagen handler om (bestilling, levering, faktura, opsigelse), i formatet `ÅÅÅÅ-MM-DD`. Kun konkrete datoer ("3. marts", "03/03", "den 12.") – ikke relative ("i går", "sidste uge"). Mangler årstallet, bruges året fra mailens modtagelsesdato. Datoer i signaturer og citerede tidligere mails tæller ikke.

## opsummering

Én sætning på dansk (højst ca. 25 ord), skrevet i tredje person om kunden: hvad vil kunden, og hvorfor. Ingen personnavne, adresser eller kontaktoplysninger.

Eksempel: "Kunden er blevet trukket to gange for marts-fakturaen og ønsker det ene beløb refunderet."
