package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation;

import jakarta.persistence.QueryHint;
import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.jpa.repository.QueryHints;
import java.util.Optional;

import static org.hibernate.jpa.HibernateHints.HINT_CACHEABLE;

public interface ApplicationInformationRepository
        extends JpaRepository<@NonNull ApplicationInformation, @NonNull Long> {

    @Query("""
		SELECT a
		FROM ApplicationInformation a
		ORDER BY a.id
		LIMIT 1
		""")
    @QueryHints(@QueryHint(name = HINT_CACHEABLE, value = "true"))
    Optional<ApplicationInformation> findApplicationInformation();
}
