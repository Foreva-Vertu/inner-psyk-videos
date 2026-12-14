"""Week 2 (Dec 15-21) specs for engine_loops. lines[0] = spoken hook."""
import sys, re
sys.path.insert(0, '/home/claude/w2'); sys.path.insert(0, '/home/claude/batch')
from scripts import S
BLUE, EMBER, VIOLET, CRIMSON = (255, 190, 40), (30, 110, 255), (235, 70, 160), (60, 50, 235)
COL = dict(BLUE=BLUE, EMBER=EMBER, VIOLET=VIOLET, CRIMSON=CRIMSON)

def F(v, l): return ("fixed", v, l)
def T(vals, l, a=0.4, s=0.5): return ("ticks", vals, l, a, s)

X = {
'11': dict(title=("SCARED IT", "MIGHT WORK"), send="ALWAYS STOPS RIGHT BEFORE IT WORKS", strikes=[(0, "LAZY")], loops="???vvvv", scenes=[
    dict(type="climb", lines=[0], counter=F("STEP 9", "ALMOST THERE"), P=dict(fall=True)),
    dict(type="stage", lines=[1, 2], counter=F("100", "EYES ON YOU"), pill=("HIGHER STAKES", 1)),
    dict(type="tags", lines=[3, 4], counter=F("1", "NAME FOR IT"), pill=("JONAH COMPLEX", 0), P=dict(texts=["JONAH", "COMPLEX"], box="YOU")),
    dict(type="door", lines=[5], counter=F("SAFE", "ZONE"), pill=("PROTECTION", 0)),
    dict(type="finish", lines=[6], counter=F("+1", "STEP"), pill=("ONE MORE STEP", 0), P=dict(item="gift"))]),
'12': dict(title=("STILL FEEL", "LIKE A FRAUD?"), send="IS BETTER THAN THEY THINK", strikes=[(0, "FRAUD")], loops="????vv", scenes=[
    dict(type="mirror", lines=[0], counter=F("1978", "FIRST NAMED"), P=dict(dim=True)),
    dict(type="tags", lines=[1, 2], counter=F("HIGH", "ACHIEVERS"), pill=("IMPOSTOR PHENOMENON", 0), P=dict(texts=["IMPOSTOR", "FEELING"], box="YOU")),
    dict(type="scale", lines=[3], counter=F("LUCK", "GETS THE CREDIT"), pill=("BLAME YOURSELF", 0), P=dict(left="LUCK", right="YOU")),
    dict(type="search", lines=[4], counter=F("0", "PROOF"), pill=("A FEELING ISN'T A FACT", 0), P=dict(lbl="THE PROOF")),
    dict(type="files", lines=[5], counter=T(["1", "2", "3"], "THINGS YOU DID", 0.4, 0.6), pill=("WRITE THEM DOWN", 0))]),
'13': dict(title=("WHY YOU PUSH", "PEOPLE AWAY"), send="DISAPPEARS WHEN IT GETS REAL", strikes=[(0, "COLD")], loops="???vvv", scenes=[
    dict(type="crowd", lines=[0], counter=F("1 IN 4", "ADULTS"), P=dict(mode="away")),
    dict(type="tags", lines=[1], counter=F("25%", "AVOIDANT"), pill=("AVOIDANT ATTACHMENT", 0), P=dict(texts=["AVOIDANT", "STYLE"], box="YOU")),
    dict(type="boundary", lines=[2, 3], counter=F("SAFE", "DISTANCE"), pill=("PROTECTION, NOT A FLAW", 1)),
    dict(type="paths", lines=[4], counter=F("CAN", "CHANGE"), pill=("STYLES CAN CHANGE", 0), P=dict(newp=1.0)),
    dict(type="connect", lines=[5], counter=F("1", "PERSON CLOSER"), pill=("LET ONE IN", 0))]),
'14': dict(title=("SELF-SABOTAGE", "PART 2"), send="NEVER GIVES IT THEIR ALL", strikes=[(5, "SCORE = WORTH")], loops="????vv", scenes=[
    dict(type="climb", lines=[0], counter=F("1978", "THE STUDY"), P=dict(fall=True)),
    dict(type="fork", lines=[1], counter=F("PILL", "CHOSEN"), pill=("THE PILL", 0), P=dict(left="TRY", right="EXCUSE")),
    dict(type="door", lines=[2, 3], counter=F("LATE", "START"), pill=("AN EXCUSE READY", 0)),
    dict(type="tags", lines=[4], counter=F("1", "PATTERN"), pill=("SELF-HANDICAPPING", 0), P=dict(texts=["SELF", "HANDICAP"], box="YOU")),
    dict(type="finish", lines=[5], counter=F("100%", "EFFORT"), pill=("TRY FULLY ONCE", 0), P=dict(item="gift"))]),
'15': dict(title=("CAN'T TAKE A", "COMPLIMENT?"), send="ARGUES WITH EVERY COMPLIMENT", strikes=[(0, "HUMBLE")], loops="???vvv", scenes=[
    dict(type="mirror", lines=[0], counter=F("1", "COMPLIMENT")),
    dict(type="search", lines=[1, 2], counter=F("1983", "SELF-VERIFICATION"), pill=("MATCHES HOW YOU SEE YOU", 0), P=dict(lbl="MATCHING FEEDBACK")),
    dict(type="alarm", lines=[3], counter=F("!", "DOESN'T FIT"), P=dict(lbl="PRAISE")),
    dict(type="tags", lines=[4], counter=F("OLD", "STORY"), pill=("NOT BROKEN", 0), P=dict(texts=["OLD", "STORY"], box="YOU")),
    dict(type="finish", lines=[5], counter=F("2", "WORDS"), pill=("THANK YOU", 0), P=dict(item="gift"))]),
'16': dict(title=("NOT LAZY.", "A MOOD PROBLEM"), send="WAITS UNTIL THE LAST MINUTE", strikes=[(0, "LAZY")], loops="????vv", scenes=[
    dict(type="bed", lines=[0], counter=F("2013", "THE STUDY")),
    dict(type="wave", lines=[1], counter=F("MOOD", "NOT TIME"), pill=("ESCAPING A FEELING", 0)),
    dict(type="tags", lines=[2], counter=F("3", "BAD FEELINGS"), P=dict(texts=["BORING", "SCARY", "TOO MUCH"], box="TASK")),
    dict(type="phone", lines=[3], counter=F("NOW", "RELIEF"), pill=("RELIEF NOW", 0)),
    dict(type="hourglass", lines=[4, 5], counter=T(["2:00", "1:30", "1:00", "0:30"], "MINUTES", 0.6, 0.5), pill=("JUST 2 MINUTES", 1))]),
'17': dict(title=("NOTHING FEELS", "GOOD ENOUGH?"), send="REDOES EVERYTHING 10 TIMES", strikes=[(0, "TOO PICKY")], loops="???vv", scenes=[
    dict(type="stacking", lines=[0], counter=T(["0%", "11%", "22%", "33%"], "RISE SINCE 1989", 0.5, 0.4)),
    dict(type="crowd", lines=[1], counter=F("40K", "STUDENTS"), P=dict(mode="millions")),
    dict(type="crowd", lines=[2], counter=F("#1", "FASTEST RISE"), pill=("OTHERS EXPECT PERFECT", 0), P=dict(mode="own")),
    dict(type="cup", lines=[3], counter=F("100%", "PRESSURE"), pill=("NOT YOUR STANDARD", 0), P=dict(mode="overflow")),
    dict(type="calm", lines=[4], counter=F("GOOD", "ENOUGH"), pill=("DONE BEATS PERFECT", 0))]),
'18': dict(title=("NO REPLY FOR", "2 HOURS?"), send="OVERTHINKS EVERY TEXT", strikes=[(0, "CRAZY")], loops="??vvvv", scenes=[
    dict(type="phone", lines=[0], counter=T(["0:30", "1:00", "1:30", "2:00"], "HOURS, NO REPLY", 0.3, 0.5)),
    dict(type="stacking", lines=[1], counter=F("WORST", "CASE"), pill=("WORST CASE", 0)),
    dict(type="tags", lines=[2], counter=F("1", "PATTERN"), pill=("CATASTROPHIZING", 0), P=dict(texts=["WORST", "CASE"], box="SILENCE")),
    dict(type="alarm", lines=[3], counter=F("OLD", "ALARM"), P=dict(lbl="YOUR BRAIN")),
    dict(type="search", lines=[4, 5], counter=F("0", "EVIDENCE"), pill=("WHAT DO I KNOW?", 1), P=dict(lbl="THE FACTS"))]),
'19': dict(title=("GUILTY WHEN", "YOU REST?"), send="CAN'T SIT STILL", strikes=[(0, "LAZY")], loops="??vvvv", scenes=[
    dict(type="battery", lines=[0], counter=T(["20", "15", "10", "5"], "MINUTES OF REST", 0.4, 0.5), P=dict(mode="drain")),
    dict(type="gears", lines=[1, 2], counter=F("ON", "DEFAULT MODE"), pill=("DEFAULT MODE NETWORK", 0), P=dict(machine=True)),
    dict(type="files", lines=[3, 4], counter=F("0", "WASTED"), pill=("PART OF THE WORK", 1)),
    dict(type="bed", lines=[5], counter=F("ON", "PURPOSE"), pill=("TAKE THE BREAK", 0))]),
'20': dict(title=("WHY REJECTION", "HURTS SO MUCH"), send="IS HURTING RIGHT NOW", strikes=[(0, "DRAMATIC")], loops="???vvv", scenes=[
    dict(type="crowd", lines=[0], counter=F("2011", "BRAIN SCAN"), P=dict(mode="lonely")),
    dict(type="mirror", lines=[1], counter=F("1", "PHOTO"), P=dict(dim=True)),
    dict(type="alarm", lines=[2], counter=F("PAIN", "REGIONS"), pill=("SAME BRAIN AREAS", 0), P=dict(lbl="PHYSICAL PAIN")),
    dict(type="calm", lines=[3, 4], counter=F("100%", "HUMAN"), pill=("NOT TOO SENSITIVE", 1)),
    dict(type="hourglass", lines=[5], counter=F("TIME", "HEALS"), pill=("GIVE IT TIME", 0))]),
'21': dict(title=("WHY YOU TEST", "PEOPLE YOU LOVE"), send="PICKS FIGHTS WHEN SCARED", strikes=[(0, "TOXIC")], loops="???vvv", scenes=[
    dict(type="talk", lines=[0], counter=F("1", "FIGHT")),
    dict(type="tags", lines=[1], counter=F("1", "PATTERN"), pill=("PROTEST BEHAVIOR", 0), P=dict(texts=["PROTEST", "BEHAVIOR"], box="YOU")),
    dict(type="scale", lines=[2, 3], counter=F("?", "STILL THERE"), pill=("ASKING FOR REASSURANCE", 1), P=dict(left="FEAR", right="YOU")),
    dict(type="crowd", lines=[4], counter=F("AWAY", "PUSHED"), P=dict(mode="away")),
    dict(type="connect", lines=[5], counter=F("SAY", "IT STRAIGHT"), pill=("I NEED REASSURANCE", 0))]),
'22': dict(title=("YOU NEVER", "ASK FOR HELP?"), send="DOES EVERYTHING ALONE", strikes=[(5, "A BURDEN")], loops="???vvv", scenes=[
    dict(type="crowd", lines=[0], counter=F("0", "ASKS"), P=dict(mode="lonely")),
    dict(type="crowd", lines=[1, 2], counter=F("2008", "THE STUDY"), P=dict(mode="hand")),
    dict(type="search", lines=[3], counter=F("2X", "OVERESTIMATE"), P=dict(lbl="REAL NUMBER")),
    dict(type="crowd", lines=[4], counter=T(["1", "2", "3", "4"], "YESES", 0.4, 0.5), pill=("PEOPLE SAY YES", 0), P=dict(mode="seen")),
    dict(type="connect", lines=[5], counter=F("1", "PERSON TODAY"), pill=("ASK ONE PERSON", 0))]),
'23': dict(title=("WHY WINNING", "FEELS EMPTY"), send="IS ALWAYS CHASING THE NEXT GOAL", strikes=[(0, "BROKEN")], loops="???vv", scenes=[
    dict(type="finish", lines=[0], counter=F("2", "DAYS LATER"), P=dict(item="gift")),
    dict(type="slot", lines=[1], counter=F("1978", "LOTTERY STUDY"), P=dict(big=True)),
    dict(type="groove", lines=[2], counter=F("FAST", "ADAPTS")),
    dict(type="tags", lines=[3], counter=F("1", "PATTERN"), pill=("HEDONIC ADAPTATION", 0), P=dict(texts=["HEDONIC", "ADAPTATION"], box="JOY")),
    dict(type="lane", lines=[4], counter=F("ROAD", "NOT FINISH"), pill=("ENJOY THE ROAD", 0))]),
'24': dict(title=("YOU GO SILENT", "IN ARGUMENTS?"), send="GOES QUIET WHEN IT GETS HEATED", strikes=[(0, "COLD")], loops="????vv", scenes=[
    dict(type="talk", lines=[0], counter=T(["70", "85", "100"], "BPM", 0.4, 0.5)),
    dict(type="wave", lines=[1], counter=F("100+", "BPM"), pill=("FLOODING", 0)),
    dict(type="alarm", lines=[2, 3], counter=F("FIGHT", "OR FLIGHT"), P=dict(lbl="YOUR BODY")),
    dict(type="hourglass", lines=[4], counter=T(["20", "15", "10", "5"], "MINUTE BREAK", 0.4, 0.5), pill=("I NEED 20 MINUTES", 0)),
    dict(type="connect", lines=[5], counter=F("BACK", "FINISH IT"), pill=("COME BACK", 0))]),
'25': dict(title=("HOOKED ON", "MIXED SIGNALS?"), send="IS STUCK ON SOMEONE UNSURE", strikes=[(0, "IN LOVE")], loops="???vvv", scenes=[
    dict(type="phone", lines=[0], counter=F("1 IN 5", "REPLIES"), P=dict(notes=["SEEN", "NO REPLY", "HEY :)"], shrink=True)),
    dict(type="slot", lines=[1, 2], counter=F("?", "NEXT REWARD"), pill=("UNPREDICTABLE REWARDS", 0)),
    dict(type="chain", lines=[3], counter=F("+1", "HOOKED"), P=dict(ball="REPLY")),
    dict(type="tags", lines=[4], counter=F("1", "BRAIN RULE"), P=dict(texts=["NOT", "NEEDY"], box="YOU")),
    dict(type="calm", lines=[5], counter=F("SAME", "EVERY DAY"), pill=("CHOOSE CONSISTENT", 0))]),
'26': dict(title=("YOU THINK YOU", "JUST GOT LUCKY?"), send="NEVER TAKES CREDIT", strikes=[(0, "JUST LUCK")], loops="????vv", scenes=[
    dict(type="slot", lines=[0], counter=F("TOP 25%", "RATE TOO LOW")),
    dict(type="ladder", lines=[1, 2], counter=F("1999", "THE STUDY"), pill=("TOP SCORERS UNDERRATE", 1)),
    dict(type="crowd", lines=[3, 4], counter=F("EASY", "FOR YOU"), pill=("NOT EASY FOR EVERYONE", 1), P=dict(mode="own")),
    dict(type="finish", lines=[5], counter=F("YOU", "EARNED IT"), pill=("I EARNED THIS", 0), P=dict(item="gift"))]),
'27': dict(title=("BEING HARD ON", "YOU BACKFIRES"), send="IS WAY TOO HARD ON THEMSELVES", strikes=[(0, "HATING YOURSELF")], loops="??vvvv", scenes=[
    dict(type="mirror", lines=[0], counter=F("1", "MISTAKE"), P=dict(dim=True)),
    dict(type="files", lines=[1], counter=F("2012", "THE STUDY"), pill=("A HARD TEST", 0)),
    dict(type="ladder", lines=[2], counter=F("LONGER", "STUDY TIME"), pill=("KIND = STUDIED LONGER", 0)),
    dict(type="climb", lines=[3, 4], counter=F("KEEP", "TRYING"), pill=("NOT SOFT", 0)),
    dict(type="talk", lines=[5], counter=F("FRIEND", "VOICE"), pill=("TALK LIKE A FRIEND", 0))]),
'28': dict(title=("CAN'T LEAVE", "AFTER 3 YEARS?"), send="IS HOLDING ON TOO LONG", strikes=[(0, "STUCK")], loops="???vv", scenes=[
    dict(type="hourglass", lines=[0], counter=F("3", "YEARS")),
    dict(type="tags", lines=[1], counter=F("1", "BIAS"), pill=("SUNK COST EFFECT", 0), P=dict(texts=["SUNK", "COST"], box="YOU")),
    dict(type="chain", lines=[2], counter=F("1985", "THE STUDY"), P=dict(ball="SPENT")),
    dict(type="drops", lines=[3], counter=F("GONE", "EITHER WAY")),
    dict(type="fork", lines=[4], counter=F("TODAY", "WOULD YOU?"), pill=("CHOOSE TODAY", 0), P=dict(left="STAY", right="GO"))]),
'29': dict(title=("MISS 1 DAY,", "QUIT IT ALL?"), send="ALWAYS STARTS OVER ON MONDAY", strikes=[(0, "WEAK")], loops="????vv", scenes=[
    dict(type="calendar", lines=[0], counter=F("1", "MISSED DAY"), P=dict(mode="scattered")),
    dict(type="tags", lines=[1, 2], counter=F("1", "EFFECT"), pill=("WHAT-THE-HELL EFFECT", 1), P=dict(texts=["WHAT THE", "HELL"], box="YOU")),
    dict(type="cup", lines=[3], counter=F("1", "SLIP"), P=dict(mode="look")),
    dict(type="calendar", lines=[4, 5], counter=F("0", "MISSED TWICE"), pill=("NEVER MISS TWICE", 1), P=dict(mode="streak"))]),
'30': dict(title=("WHY YOU HIDE", "YOUR FEELINGS"), send="SAYS I'M FINE WHEN THEY'RE NOT", strikes=[(4, "TOO MUCH")], loops="???vvv", scenes=[
    dict(type="mirror", lines=[0], counter=F("1", "FEELING HIDDEN"), P=dict(dim=True)),
    dict(type="talk", lines=[1], counter=F("2003", "THE STUDY"), pill=("HIDING IN A TALK", 0)),
    dict(type="wave", lines=[2], counter=F("UP", "THEIR BP"), pill=("PARTNER'S BLOOD PRESSURE", 0)),
    dict(type="connect", lines=[3, 4], counter=F("FELT", "ANYWAY"), pill=("PEOPLE FEEL IT", 0)),
    dict(type="talk", lines=[5], counter=F("SAY", "IT GENTLY"), pill=("SAY IT GENTLY", 0))]),
'31': dict(title=("1 INSULT BEATS", "10 COMPLIMENTS?"), send="CAN'T LET ONE COMMENT GO", strikes=[(0, "TOO SENSITIVE")], loops="???vvv", scenes=[
    dict(type="scale", lines=[0], counter=F("1 VS 10", "INSULT VS PRAISE"), P=dict(left="1 INSULT", right="YOU")),
    dict(type="tags", lines=[1], counter=F("2001", "THE REVIEW"), pill=("BAD BEATS GOOD", 0), P=dict(texts=["BAD", "GOOD"], box="BRAIN")),
    dict(type="alarm", lines=[2, 3], counter=F("MORE", "WEIGHT"), P=dict(lbl="BAD MOMENTS")),
    dict(type="files", lines=[4, 5], counter=T(["1", "2", "3"], "GOOD THINGS", 0.6, 0.6), pill=("EVERY NIGHT", 1))]),
}

V = {}
for s in S:
    n = s['slug'][:2]; x = X[n]
    lines = [s['hook']] + s['lines']
    assert len(x['loops']) == len(lines), (n, len(x['loops']), len(lines))
    cov = sorted(l for sc in x['scenes'] for l in sc['lines'])
    assert cov == list(range(len(lines))), (n, cov)
    V[n] = dict(slug=s['slug'], color=COL[s['color']], end=s['end'], lines=lines, scenes=x['scenes'], hook=x['title'],
                send=x['send'], comment=True, loops=list(x['loops'].replace('v', 'v')), strikes=x['strikes'],
                send_text="Send this to " + s['send'], caption=s['cap'], tags=s['tags'])

if __name__ == '__main__':
    print(len(V), 'specs ok')
