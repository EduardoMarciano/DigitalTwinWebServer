package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.applicationinformation;

import org.jspecify.annotations.NonNull;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import java.util.Optional;

public interface ApplicationInformationRepository
        extends JpaRepository<@NonNull ApplicationInformation, @NonNull Long> {

    @Query("""
		SELECT a
		FROM ApplicationInformation a
		ORDER BY a.id
		LIMIT 1
		""")
    Optional<ApplicationInformation> findApplicationInformation();
}
