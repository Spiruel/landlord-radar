# Landlord Buster

The database gave me two answers to the same question, and I believed the wrong one.

I'd matched a rental advert to a specific house by its map pin, cross-referenced that house against the national Energy Performance Certificate register, and got back an F. Illegal to let, under the minimum energy efficiency standard that's applied to private rentals since 2018. Except the same house, in the same table, under a different certificate number, said E four months ago. Two real certificates, one property, and my code had simply picked whichever one came out of the database first. The correct answer had been sitting in my own cache the entire time. I just hadn't thought to ask which one was newer.

That's more or less the whole story of building this thing, condensed into one bug: the data you want is almost always somewhere in the pile, and most of the actual work is asking it the right question rather than finding it in the first place.

## The problem, which is boring, which is why nobody's fixed it

Every council in England is required to publish a public register of licensed HMOs — houses in multiple occupation, the shared houses and student lets that make up a real slice of the private rented sector. "Publish" is carrying a lot of weight in that sentence. One council hands it over as a PDF, scanned at a slight angle, of what was clearly a spreadsheet in a previous life. Another gives you an Excel file with a header merged across four columns and a licence number field that's sometimes a number and sometimes a date, depending, I assume, on who was typing that week. A few licence only the bare legal minimum and call it a policy.

None of them check their register against what's actually being advertised. So a five-bedroom house share with no licence, or a lapsed one, or an EPC rating that makes the letting illegal, is invisible to anyone who isn't manually holding one advert against one register at a time. Nobody does that at scale, because it's tedious in a way that resists getting funded or getting attention. It just sits there, mismatched, indefinitely. I decided to see what would happen if something did the checking.

## What it actually does

The pipeline scrapes OpenRent, then cross-references every listing against five public sources at once: the relevant council's HMO register, the national EPC database (4.44 million records, cached locally so I'm not hammering anyone's server), Ordnance Survey's Open UPRN dataset (6.9 million property coordinates — no address text, that part's licensed separately and gets joined back in from the EPC side), the government's PRS Exemptions Register, and postcodes.io for resolving a postcode down to an actual council and ward.

None of that was built to talk to any of the rest. Getting it to was the actual project.

The hard part turned out to be identity, not access. OpenRent listings don't carry a house number — not occasionally, all of them, zero of 4,018 in the batch I'm working from — for reasonable privacy reasons that happen to make my life difficult. So matching "Sycamore Road" to a specific licensed property on Sycamore Road isn't a string comparison, it's a probabilistic scoring problem, and an early, naive version of that scoring gave two completely unrelated houses on the same street a 27% chance of being the same property, purely for sharing a postcode. Once you've already narrowed the search to one street, agreeing on the postcode tells you almost nothing; I hadn't accounted for that, and the fix was less "add more data" than "stop double-counting the data I already had."

Where the address text runs out — which is most of the time — the advert's own map pin does the job instead: reverse-geocoded against the UPRN coordinates, then joined to whichever EPC record shares that exact property reference. Two separate routes to the same building, and I made a rule for myself early on that I've stuck to since: never blend them into one confidence number. Every flag this thing produces carries two figures — how sure I am I've got the right building, and how sure I am, given that, that the alleged breach is real — because "I'm not sure this is the right house" and "I'm not sure this is illegal" send a reviewer to check completely different things, and folding them together just hides which one is actually shaky.

## What it found, and what it couldn't check at all

4,018 listings scraped, nationally. Only five councils currently have a register loaded — Manchester, Lambeth, Stockport, Waltham Forest, and Barking and Dagenham — which means the honest starting point is that only 1,501 of those listings, 37%, sit somewhere I can actually check anything against. The other 63% were scraped from councils I simply haven't got the paperwork for yet. That's not a caveat I'm burying; it's most of the reason the final number is small.

Of those 1,501, the queue currently holds 34 flagged properties. Here's where they sit, for the ones I could tie confidently to one specific council:

| Council | Adverts checked | Flagged | Rate |
|---|---:|---:|---:|
| Waltham Forest | 293 | 3 | 1.02% |
| Barking and Dagenham | 301 | 3 | 1.00% |
| Stockport | 116 | 1 | 0.86% |
| Lambeth | 363 | 3 | 0.83% |
| Manchester | 428 | 2 | 0.47% |

Normalised, the councils look far less different from each other than the raw counts would suggest — everywhere sits somewhere around one flag per hundred adverts, not the dramatic regional split I half-expected going in. (Twenty-two of the thirty-four don't resolve to a single council with enough confidence to put in that table at all yet, which is its own small, separate project.)

Of the 34, six sit at what I've labelled STRONG severity, reserved for the handful of check types — a confirmed sub-standard EPC, mainly — where there's no interpretive layer between the flag and an actual statutory breach, assuming the identification is right. The other 28 are lower-confidence and mostly say the same thing in different words: a street with more structurally-licensable adverts on it than the register has licences for, which tells you *something* is unlicensed on that street without telling you which house. Twenty-five of the 34, in fact, sit between 0.3 and 0.4 on my own confidence scale — barely past the threshold I set for including them at all. This is not a landslide. It's a list worth someone's afternoon.

Broken down by what actually tripped the flag, out of 918 individual checks that fired across the run: 389 for no licence under a selective scheme, 225 for no mandatory HMO licence at all, 145 for no licence under an additional scheme, 106 for advertising more bedrooms than the EPC's own habitable-room count supports, 46 for a bedroom implausibly small to sleep in, 7 for a confirmed sub-standard EPC, and 6 for a blanket "no DSS" exclusion that a county court has already ruled counts as indirect discrimination. The licensing gaps dominate everything else by an order of magnitude, which says more about how thin England's HMO enforcement actually is than it does about my code.

## Two more things the data taught me, neither of them flattering

Having found the duplicate-certificate bug, I did the thing every developer does immediately afterwards: assumed there was more of it hiding nearby. My reasoning went like this — if a neighbouring building has no EPC on file at all, maybe its certificate simply hasn't reached my copy of the register yet, and I'm confidently pointing at the wrong house purely because the right one is temporarily invisible to me. So I rewrote the matching to treat every uncertified building nearby as a competing candidate, on the theory that ignoring them was overconfident. Tested against real data, that change took a genuinely correct identification's confidence from 0.57 down to 0.23. It turns out most houses with no EPC on file simply haven't been sold or re-let in a decade, which is real evidence *against* one being an actively advertised rental — not the neutral gap I'd assumed it was. I reverted the change inside an hour, and left the arithmetic that disproved it sitting in a comment directly above the line, mostly so future-me doesn't try the same "obviously more careful" fix twice.

The other one had nothing wrong with it at all, which is somehow worse. A 90%-confidence match landed on a house that, by every account I could check afterwards, wasn't the one being advertised. The listing's own map pin sat five metres from the house my system picked, and fifty-eight metres from the one it should have. My code did precisely what it was built to do; the pin was simply dropped on the wrong side of the street by whoever placed it. There's no clever fix for a mistake made upstream of you, in someone else's data, before it ever reaches your pipeline — only a system honest enough about its own reasoning that a person checking its work has something to check it against.

## What this deliberately refuses to do

It doesn't publish anything, and it isn't going to name anyone here either. Every flag carries the specific statute it's alleged to breach — a flag with no citation attached isn't a flag, as far as I'm concerned, it's an opinion — and every single one exists to be read by a person before it means anything at all. The output is a ranked list for a human to work through, with the reasoning laid out plainly enough that they don't have to trust my scoring to use it. It is very much not an algorithm handing down a verdict, and I'd trust it a lot less if it tried to be one.

## What's next

The honest answer to "how many rogue landlords are actually out there" is that this can't tell me yet, and I'd be misrepresenting it if I held up 34 addresses as an estimate of anything beyond "34 addresses." Getting closer means closing a specific set of gaps, roughly in the order I plan to do it:

- **Landlord-level entity resolution.** Right now I cluster by the advertiser's displayed name, which is exactly as reliable as it sounds. Every advert also comes with a phone number, which is sitting in the database completely unused despite being a far stronger fingerprint — that's the next thing I build, probably joined against Companies House's free API once a licence-holder's registered name can be matched against it.
- **Land Registry ownership data**, once entities exist to hang it off, so a corporate or overseas buyer with a recent sale on a flagged property becomes a real corroborating signal instead of an interesting coincidence.
- **Scotland**, which has — for once, genuinely — better public data than England: one national register, and a legal requirement that the registration number appear directly in the advert. No address matching required at all. I'm almost annoyed at how much easier that would be.
- **An actual validation harness**, checked against adjudicated First-tier Tribunal rent repayment order decisions, once the queue has produced enough real outcomes to check my confidence numbers against something other than my own confidence in them.

Most of what stands between a tenant and the protections they're legally entitled to isn't malice. It's that nobody, until now, was cross-referencing the paperwork.
