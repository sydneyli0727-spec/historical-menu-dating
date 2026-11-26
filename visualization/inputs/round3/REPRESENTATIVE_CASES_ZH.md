# 六个真实菜单预测案例

本册只引用 Round 3 保存预测，加载模型的推理仅用于一致性核查。六例均来自原 test，六个重复组不同；这是目的性展示选择，不是随机样本，也不另算六例准确率。完整文本为已保存的清洗后模型输入，未截断或改写；原菜名和条目关联另存于 cases/，用于追溯，不代表本轮重新清洗数据。

M1/M2/M3 是三个学习系统，B0 是多数类基准；M2 为验证预选系统，不能把“旧测试分数最高的 M1”与“验证预选”混为一谈。

| 案例 | menu_id | 真实年份 | 真实时期 | B0 | M1 | M2 | M3 | 类型 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C01 | 21039 | 1898 | pre1900 | 1900s | pre1900 | pre1900 | pre1900 | 早期菜单正确预测 |
| C02 | 26544 | 1980 | 1960plus | 1900s | 1960plus | 1960plus | 1960plus | 后期菜单正确预测 |
| C03 | 12492 | 1900 | 1900s | 1900s | pre1900 | pre1900 | pre1900 | 相邻时期共同误判 |
| C04 | 12555 | 1900 | 1900s | 1900s | pre1900 | pre1900 | 1900s | 字符系统正确、词系统错误 |
| C05 | 14343 | 1901 | 1900s | 1900s | 1900s | 1900s | pre1900 | 词系统正确、字符系统错误 |
| C06 | 30750 | 1935 | 1920_1939 | 1900s | 1960plus | 1960plus | 1960plus | 词表覆盖失败与较远时期误判 |

## C01 早期菜单正确预测

menu_id：21039；来源日期：1898-12-21；真实时期：pre1900；地点：Delmonico's；状态：complete；菜名数：24。六例年份均与原始 Menu.csv 对照一致。

| 模型 | 保存预测 | 模型信息 |
| --- | --- | --- |
| B0 | 1900s | Majority Classifier；训练多数类 |
| M1 | pre1900 | Word TF-IDF + Linear SVM；C=0.3 |
| M2 | pre1900 | Word TF-IDF + Logistic Regression；C=3.0 |
| M3 | pre1900 | Character TF-IDF + Linear SVM；C=1.0 |

选择理由：三种学习系统均正确；展示原始法语菜名内容。

解释边界：不能据单个正确案例认定模型学到了普遍历史规律。

模型实际输入全文：

```text
aiguiellettes de bass a la joinville
bisque de crevettes
bonbons
cafe
celeri
choux de bruxelles
consomme britannia
croutes aux ananas
devises
filet de boeuf sauce madere
fruits
glaces fantaisies
haricots verts
huitres
olives
petits fours
petits pois francais
pigeonneaux
pommes de terre moelleuse
poulets sautes a la genin
radis
ris de veau aux fines herbes
salade de celeri
sorbet au kirsch
```

完整输入文件：[模型文本](cases/C01_menu_21039_model_text.txt)；[原始菜名](cases/C01_menu_21039_original_names.txt)。原始 MenuItem → MenuPage → Menu 与 Dish 的关联行见 [原始条目追溯表](cases/original_menu_item_trace.csv)。

## C02 后期菜单正确预测

menu_id：26544；来源日期：1980-08-09；真实时期：1960plus；地点：Plomberg；状态：complete；菜名数：13。六例年份均与原始 Menu.csv 对照一致。

| 模型 | 保存预测 | 模型信息 |
| --- | --- | --- |
| B0 | 1900s | Majority Classifier；训练多数类 |
| M1 | 1960plus | Word TF-IDF + Linear SVM；C=0.3 |
| M2 | 1960plus | Word TF-IDF + Logistic Regression；C=3.0 |
| M3 | 1960plus | Character TF-IDF + Linear SVM；C=1.0 |

选择理由：三种学习系统均正确；与早期案例跨语言、跨时期对照。

解释边界：1960plus 是宽类，正确不等于预测出了 1980 这个年份。

模型实际输入全文：

```text
artischoken
eirschwammerl
grune bohnen
kaffee
klare suppe mit markknoderl
kleines geback
neue crevelten mit marinierten apfeln
paradeisermousse mit basilikum
reibedatschies
rollchen vom milchkalbstuck
sorbet von der passionsfrucht
st petersfisch
waldhimbeeren und sorbet
```

完整输入文件：[模型文本](cases/C02_menu_26544_model_text.txt)；[原始菜名](cases/C02_menu_26544_original_names.txt)。原始 MenuItem → MenuPage → Menu 与 Dish 的关联行见 [原始条目追溯表](cases/original_menu_item_trace.csv)。

## C03 相邻时期共同误判

menu_id：12492；来源日期：1900-04-20；真实时期：1900s；地点：Wilson College Alumnae Association；状态：complete；菜名数：14。六例年份均与原始 Menu.csv 对照一致。

| 模型 | 保存预测 | 模型信息 |
| --- | --- | --- |
| B0 | 1900s | Majority Classifier；训练多数类 |
| M1 | pre1900 | Word TF-IDF + Linear SVM；C=0.3 |
| M2 | pre1900 | Word TF-IDF + Logistic Regression；C=3.0 |
| M3 | pre1900 | Character TF-IDF + Linear SVM；C=1.0 |

选择理由：真实 1900 年，三种学习系统都预测为 pre1900；多数类基准本例正确。

解释边界：1900 是人为分类边界；不能认为菜名在该年发生突变，也不能据单个词确定错判原因。

模型实际输入全文：

```text
almonds
blue point oysters
bonbons
cafe noir
consomme en tasse
coquilles of crab meat
fancy glace
filet of beef
french peas
fromage
olives
roast quail
salad flanders
toasted crackers
```

完整输入文件：[模型文本](cases/C03_menu_12492_model_text.txt)；[原始菜名](cases/C03_menu_12492_original_names.txt)。原始 MenuItem → MenuPage → Menu 与 Dish 的关联行见 [原始条目追溯表](cases/original_menu_item_trace.csv)。

## C04 字符系统正确、词系统错误

menu_id：12555；来源日期：1900-08-21；真实时期：1900s；地点：Long Beach Hotel；状态：complete；菜名数：20。六例年份均与原始 Menu.csv 对照一致。

| 模型 | 保存预测 | 模型信息 |
| --- | --- | --- |
| B0 | 1900s | Majority Classifier；训练多数类 |
| M1 | pre1900 | Word TF-IDF + Linear SVM；C=0.3 |
| M2 | pre1900 | Word TF-IDF + Logistic Regression；C=3.0 |
| M3 | 1900s | Character TF-IDF + Linear SVM；C=1.0 |

选择理由：仅 M3 在三个学习系统中判对；B0 也因猜多数类而正确。

解释边界：不能据这一例推断字符表示整体更好，或断言某个拼写片段导致纠正。

模型实际输入全文：

```text
biscuits fortoni
bouchees a la cardinal
coffee
crackers and cheese
elixir de volaille a la cavour
filet de boeuf pique renaissance
fruit
gherkins
green corn
little necks
medaillon of bluefish a la laguipierre
new lima beans
olives
petits fours
philadelphia spring chicken roti a la casserole
potatoes croquettes
salade romaine
sapho punch
sliced cucumbers
sliced tomatoes
```

完整输入文件：[模型文本](cases/C04_menu_12555_model_text.txt)；[原始菜名](cases/C04_menu_12555_original_names.txt)。原始 MenuItem → MenuPage → Menu 与 Dish 的关联行见 [原始条目追溯表](cases/original_menu_item_trace.csv)。

## C05 词系统正确、字符系统错误

menu_id：14343；来源日期：1901-06-28；真实时期：1900s；地点：Kappa Alpha；状态：complete；菜名数：19。六例年份均与原始 Menu.csv 对照一致。

| 模型 | 保存预测 | 模型信息 |
| --- | --- | --- |
| B0 | 1900s | Majority Classifier；训练多数类 |
| M1 | 1900s | Word TF-IDF + Linear SVM；C=0.3 |
| M2 | 1900s | Word TF-IDF + Logistic Regression；C=3.0 |
| M3 | pre1900 | Character TF-IDF + Linear SVM；C=1.0 |

选择理由：M1/M2 判对，M3 误判为 pre1900；作为 C04 的反向对照。

解释边界：不能据这一例否定所有字符模型；本轮也没有检验其他字符配置。

模型实际输入全文：

```text
amandes salee
apollinaris
asperges en branches viniagrette
cafe noir
celeri
cigarettes
concombre pommes parisienne
consomme printaniere
cotlettes d agneau de printeps
fromage d oka
gateaux assortis
olives
petit bombes mitralieuse
petit clovises
pluvier roti sur canape
punch surprise
segars
tomate farcie
truite au blue sauce cardinal
```

完整输入文件：[模型文本](cases/C05_menu_14343_model_text.txt)；[原始菜名](cases/C05_menu_14343_original_names.txt)。原始 MenuItem → MenuPage → Menu 与 Dish 的关联行见 [原始条目追溯表](cases/original_menu_item_trace.csv)。

## C06 词表覆盖失败与较远时期误判

menu_id：30750；来源日期：1935-12-08；真实时期：1920_1939；地点：Galicia Center；状态：complete；菜名数：8。六例年份均与原始 Menu.csv 对照一致。

| 模型 | 保存预测 | 模型信息 |
| --- | --- | --- |
| B0 | 1900s | Majority Classifier；训练多数类 |
| M1 | 1960plus | Word TF-IDF + Linear SVM；C=0.3 |
| M2 | 1960plus | Word TF-IDF + Logistic Regression；C=3.0 |
| M3 | 1960plus | Character TF-IDF + Linear SVM；C=1.0 |

选择理由：三种学习系统均错，保存模型对本例的 TF-IDF 都是全零；文本以希腊字母为主并夹杂拉丁字母。

解释边界：不是理解该语言后的年代判断；不能声称字符特征已解决所有语言覆盖问题。

模型实际输入全文：

```text
kαφφεσ aργυροκαστρου
μαγειριτσα κονιτσησ
οινοσ αργυροχασρου
ορεχτιχα πρεθεξησ
πιττεσ πωγωνιου
σαλατα δρυινουποεεωσ
τυροσ δωδωνησ
ψητο μετσοθου
```

完整输入文件：[模型文本](cases/C06_menu_30750_model_text.txt)；[原始菜名](cases/C06_menu_30750_original_names.txt)。原始 MenuItem → MenuPage → Menu 与 Dish 的关联行见 [原始条目追溯表](cases/original_menu_item_trace.csv)。

C03 的 roast quail 与 M1 中 pre1900 的高权重词 quail 有词面重合，相关系数来自已保存 top_features；这只是可核查线索，未据此宣称它单独导致错判。C06 的全零特征已核查，线性分类在该输入下不能依靠词项内容，不能把输出解释成理解了其饮食语义。
