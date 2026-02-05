import numpy
import pandas
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


#a1:
def cerinta1():
    angajati_df = pandas.read_csv("data_in/E_NSAL_2008-2021.csv")
    populatie_df = pandas.read_csv("data_in/PopulatieLocalitati.csv")
    pacienti_df = pandas.read_csv("data_in/Pacienti.csv")
    pacienti_apply_df = pandas.read_csv("data_in/Pacienti_apply.csv")

    ani_coloane = ['2008','2009','2010','2011','2012','2013','2014','2015','2016','2017','2018','2019','2020','2021']
    #gasirea anului cu maximul pt fiecare localitate
    rezultate = []

    for idx, row in angajati_df.iterrows():
        siruta = row['SIRUTA']

        #extragem valorile pt ani
        valori_ani = row[ani_coloane]

        #gasim anul cu maximul
        valori_numerice = pandas.to_numeric(valori_ani, errors='coerce')

        if valori_numerice.isna().all():
            continue

        an_max = valori_numerice.idxmax()

        if pandas.isna(an_max):
            continue

        rezultate.append({
            'Siruta': siruta,
            'Anul': an_max
        })
    rezultat_df = pandas.DataFrame(rezultate)
    rezultat_df.to_csv("data_out/Cerinta1.csv", index=False)

    return angajati_df, populatie_df, pacienti_df, pacienti_apply_df

#a2
def cerinta2(angajati_df, populatie_df):
    ani_coloane = ['2008', '2009', '2010', '2011', '2012', '2013', '2014', '2015', '2016', '2017', '2018', '2019',
                   '2020', '2021']
    df_complet = pandas.merge(angajati_df, populatie_df, left_on='SIRUTA', right_on='Siruta', how="inner")

    rezultate_judete = []

    judete = df_complet['Judet'].dropna().unique()

    for judet in judete:
        df_judet = df_complet[df_complet['Judet'] == judet]

        if len(df_judet) == 0:
            continue

        populatie_judet = df_judet['Populatie'].sum()

        if populatie_judet == 0:
            continue

        rand_judet = {'Judet': judet}

        rate_anuale = []

        for an in ani_coloane:
            #suma angajatilor in judet pt anul resp
            angajati_an = df_judet[an].sum()

            #rata ocuparii ca angajati/populatie

            rata = angajati_an/populatie_judet if populatie_judet > 0 else 0

            rand_judet[str(an)] = rata
            rate_anuale.append(rata)

        rand_judet['RataMedie'] = numpy.mean(rate_anuale) if rate_anuale else 0
        rezultate_judete.append(rand_judet)

    rezultat_df = pandas.DataFrame(rezultate_judete)
    rezultat_df = rezultat_df.sort_values('RataMedie', ascending=False)
    coloane_ordine = ['Judet'] + [str(an) for an in ani_coloane] + ['RataMedie']
    rezultat_df = rezultat_df[coloane_ordine]

    rezultat_df.to_csv('data_out/Cerinta2.csv', index=False)
    return df_complet

#b1:
def analiza_discriminanta(pacienti_df, pacienti_apply_df):
    #variabila tinta
    target_col = 'DECISION'

    #variabile predictor
    feature_cols = ['L_CORE','L_SURF','L_02','L_BP','SURF_ST','CORE_ST','BP_ST']

    pacienti_df = pacienti_df.dropna()

    #separare variabile predictor si tinta
    x_train = pacienti_df[feature_cols]
    y_train = pacienti_df[target_col]

    #aplicare analiza
    lda = LinearDiscriminantAnalysis()
    lda.fit(x_train, y_train)

    #calculare scoruri discriminante
    x_lda = lda.transform(x_train)

    #creare df cu scoruri unde nr de scoruri e nr de componente
    num_scoruri = x_lda.shape[1]
    col_names = [f'Z{i+1}' for i in range(num_scoruri)]

    scoruri_df = pandas.DataFrame(x_lda, columns=col_names)

    #adaugam id si decision pt context
    scoruri_df['Id'] = pacienti_df['Id'].values
    scoruri_df['DECISION'] = pacienti_df[target_col].values

    #reordonam coloanele
    coloane_ordine = ['Id', 'DECISION'] + col_names
    scoruri_df = scoruri_df[coloane_ordine]

    scoruri_df.to_csv('data_out/z.csv', index=False)

    #predictie pe pacients apply - extra
    pacienti_apply_complet_df = pacienti_apply_df.dropna()
    x_apply = pacienti_apply_complet_df[feature_cols]
    predictii = lda.predict(x_apply)

    predictii_df = pandas.DataFrame({
        'Id': pacienti_apply_df['Id'].values,
        'Predictie_LDA': predictii
    })


    # Salvarea predictiei pentru setul de aplicare
    predictii_df.to_csv('data_out/Predictii.csv', index=False) #set mic de date de comparat => rezultate identice

def main():
    angajati_df, populatie_df, pacienti_df, pacienti_apply_df = cerinta1()
    df_complet = cerinta2(angajati_df, populatie_df)
    scoruri_df = analiza_discriminanta(pacienti_df, pacienti_apply_df)

if __name__ == "__main__":
    main()