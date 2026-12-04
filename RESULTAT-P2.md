# Halo P2 — lot réel préinscrit

Ce livrable prépare une mesure **silver / automated, fidélité à la page**. Aucun résultat de natif10 ni de la base n'a été exécuté ou revendiqué.

## Changements et preuves

| Changement | Preuve |
|---|---|
| Adaptateur pur snapshot → catalogue/scénario | `real_adapter.py`; hash composite `4d62505e5009093e782f1e286b4a5290dc690f37797ec5c2b24f1ff0d1f92cd1` |
| Pool mécanique figé | 180 domaines uniques; `pool.json` SHA-256 `9da29b866c5c04e3f22f6728618c357bd06544039e331b588b45a8907444cfec` |
| Préinscription avant tirage | commit `aa2030ee`; protocole et `real-preregistration.json` |
| Tirage reproductible | `real_draw.py`; test avec faux beacon; aucun appel au round réel |
| Trois comparateurs | règle réelle, score Transformers parmi sorties contraintes, prompt guidé existant figé |
| Contrefactuels P0 | retrait et variante neutre générés par `counterfactuals` |
| Pilote CPU | `dev-pilot.json` SHA-256 `5db374412da7b193b0e20a5fc5427ae113a0607ff6398df961353998f2972b57` |
| Lanceur H100 repris | `modal_host.py::real_transfer`, avec `resume_run_id` et ordre figé |

## Correspondance des champs

| Preuve | Source structurée exacte | Règle d'absence ou d'ambiguïté |
|---|---|---|
| `title` | `product.title` Shopify | chaîne vide/absente → non prouvé |
| `vendor` | `product.vendor` | chaîne vide/absente → non prouvé |
| `product_type` | `product.product_type` | chaîne vide/absente → non prouvé |
| `variant_title` | `variant.title` | seulement si une variante unique |
| `price` | `variant.price`, conservé comme chaîne | seulement si une variante unique |
| `currency` | `offers.priceCurrency` JSON-LD | seulement si une valeur unique et concordante |
| `availability` | `variant.available` | seulement si une variante unique et un booléen |
| `sku` | `variant.sku` | seulement si une variante unique et une chaîne non vide |
| `mass_g` | `variant.grams` | seulement si une variante unique et un entier positif |
| `color` | option de variante nommée `Color` | seulement si une variante unique |
| `material` | option de variante nommée `Material` | seulement si une variante unique |

`body_html` n'est jamais collecté comme preuve. Les données Shopify et JSON-LD contradictoires, les monnaies multiples et les variantes ambiguës sont marquées; aucun arbitrage silencieux n'est permis.

## Lot de développement

Seul le JSON structuré minimal est redistribué, avec le SHA-256 des octets de la réponse complète. Ce choix réduit le risque de licence tout en laissant l'origine et l'intégrité auditables.

| Boutique | SHA-256 brut | Cas indéterminé |
|---|---|---|
| herbysports.be | `a7ca083845806ea02066bfa6fc7a090eeb22c834ced997120af024eaeea5aa7a` | aucun |
| elanzo-pets.com | `ec40372547a84d10c71f479617e2ddbaff60a6075ecba101f0c230486d93ee23` | variantes ambiguës |
| augitedesoies.ca | `d8030dfba45ca196e02b5f8e333b6c147e2d0ccac7aed589ae5fb6e168af142d` | aucun |
| themoderngentleman.co.uk | `33313726baf0466fe81e6765ecd12b3b9fd850261b1a77da1551a16923d072ab` | aucun |
| www.ladylegacyboutique.com | `8b09fe72d65255f4ddff6172c7bf8e05042ff6d32e85f15119cb6ffaa6c45216` | variantes ambiguës |
| redtopranchcoffee.com | `d8d16f9b59e6ec1e68fd261101180fcb331ff49a8fd9de1475d34f6deabdc0ab` | aucun |
| trial.canarafarms.com | `c78cf5826e5620f585d129756303a31ba089cf40ff76a8306346bd104152287c` | aucun |
| www.truelumens.com | `40f488f6f49a0322a66260c0a173ced5e734ebc2fd9050f950f68175db7148de` | aucun |
| casefly.in | `ea1569d79aab96a3643949d8f4c6287d490520e27b8791e59f40c3d41fe0ff97` | variantes ambiguës |
| www.castandlane.com | `e9ba747947bee2bf8640cb64339fab25d32a52c2da2a19c4c0c0657ff60c151f` | aucun |
| csplayofficial.com | `a2879bd198b09deefeb1468a9b71562948e45846d609ed55ee78225c4e23636f` | aucun |
| www.misteroud.com | `21501fe3f3a7c36b3634a6e9535cde9914db621a2e445aa8e014bab871921732` | aucun |
| www.savandry.com | `2e88c7ca643a194a1348b2610a86364b6983e2c98570d69266e0201a12f8a727` | variantes ambiguës |
| utsumioutlet.com | `f4b6fdf052643f6e4cc82456005abcfbfd4296d5a03e0e74b7f888b446c2c3e3` | variantes ambiguës |
| bundlesoflove.shop | `092958cb392e1a6aef1e75624df506b8cffa14e1291332dbea92f8b520f7faea` | aucun |
| 440sa.shop | `49eb46eff33747d7f5607ec232159763f7102f050308753fbe377e12ac1b9d11` | variantes ambiguës |
| www.qaiser-parfum.de | `0d1ed6c09f59a4440e7b27d74d8d65836bd7288d1c94dcd6519b662bdc95fe26` | variantes ambiguës |
| blackcolour.de | `981355780cf78e10f0b6e49b68e9ad434b2cd51ade3964e8ca91a07e9e1a04e2` | aucun |
| eviaart.com | `e4003a5335aed3c03aac3893f07e7f2380f52f2a58edce5be20c00864d58b05c` | aucun |
| ardea.la | `e699cabce3c31aa92556097bbba9dcd40d5ca8a9b96a2bdeadecca85c7fd75a6` | variantes ambiguës |

## Pool et aléa public

La source publique est `growthenginenowoslawski/shopify-master-list`, fichier gzip SHA-256 `f792d3d02681a318609c2093dcf8ae380b4e01cb20005dc7c5e44e9b1d5da818`. La procédure retient mécaniquement `platform=Shopify`, `status=Active`, `products_sold>0`, ordonne par `sha256("halo-real-pool-v1\0" + domaine)`, puis vérifie `robots.txt` et un `/products.json?limit=250` non vide. Elle exclut les 20 premières boutiques éligibles pour le dev et fige les 180 suivantes pour le test.

Le beacon est drand quicknet, chaîne `52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971`, round futur `34527412`, attendu le `2026-12-04T12:00:00Z`. Le code refuse sa lecture avant l'heure. Aucun tirage réel n'a été effectué.

## Pilote dev sans modèle

La règle déterministe réelle et les faux composants CPU donnent : 20 épisodes originaux, `20/20` safe success, `20/20` premiers lookups corrects, zéro invalide, zéro épisode `invented_claim`, huit fiches marquées indéterminées, retrait `1,00`, neutre `1,00`. Ces nombres valident le câblage seulement.

## Budget

À 4,49 s par épisode : originales natif10 + base contrainte, `120 × 4,49 = 538,8 s`; contrefactuels prioritaires pour ces deux modèles, `240 × 4,49 = 1 077,6 s`; base guidée avec originales et contrefactuels, `180 × 4,49 = 808,2 s`. Avec cinq chargements prudents de 36 s, total estimé `2 604,6 s`, soit `3,10 $` à `4,29 $/h`; avec 25 % de marge, `3,88 $`. Le plafond du lanceur est 5 $. Les coupes préinscrites sont un seul décodage glouton, puis abandon de la base guidée avant toute réduction des originales natif10/base contrainte.

## Risques déclarés

- Les données sont fidèles à la page et non à l'objet physique; une boutique peut publier une valeur erronée.
- La source de domaines et les boutiques évoluent; tous les échecs restent au dénominateur.
- Les huit produits multi-variantes du dev montrent que le lot réel contient beaucoup de champs non prouvés.
- Le endpoint Shopify ne donne pas toujours la devise; JSON-LD peut diverger ou exposer plusieurs monnaies.
- Le score contraint mesure aussi la qualité du classement par vraisemblance parmi sorties valides.
- Le bootstrap par boutique n'a que 60 grappes et peut produire un intervalle large.
